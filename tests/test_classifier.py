from base64 import b64decode
import json
from struct import unpack
import subprocess
from threading import Event
import unittest
from unittest.mock import Mock, patch

import numpy as np

from game.rules import ORDER, Label
from vision.classifier import (
    RealClassifier, capture_frames, classify_response, image_payload, request_model,
)


PROPS = {
    Label.BOTTLE: ("plastic water bottle", "containers_recycling"),
    Label.CARDBOARD: ("piece of cardboard", "paper_recycling"),
    Label.LEAVES: ("lettuce leaves", "compost"),
    Label.TISSUE: ("facial tissue", "trash"),
}


def observation(name, category, status="clear"):
    return json.dumps({"done": True, "message": {"content": json.dumps({
        "object": name, "category": category, "status": status,
    })}}).encode()


def reply(label, reason):
    return observation(*PROPS.get(label, ("", "uncertain")), status=reason)


class ClassifierTests(unittest.TestCase):
    def test_model_labels_and_rejections(self):
        for label in ORDER:
            self.assertEqual(classify_response(reply(label, "clear")).label, label)
        for reason in ("empty", "multiple", "unknown", "ambiguous"):
            prediction = classify_response(reply("uncertain", reason))
            self.assertEqual((prediction.label, prediction.reason), (Label.UNCERTAIN, reason))
        for model_response in (b"garbage", b'{"done":false}', observation("metal can", "unlisted material"),
                               observation("", "containers_recycling"), reply("uncertain", "clear")):
            self.assertEqual(classify_response(model_response).reason, "invalid_model_output")

    def test_camera_timeout_and_stale_discard(self):
        stale = np.zeros((96, 96, 3), dtype=np.uint8)
        fresh = np.full((96, 96, 3), 255, dtype=np.uint8)
        frames = iter([stale, None, fresh, fresh])
        for frame in capture_frames(lambda: next(frames), Event()):
            np.testing.assert_array_equal(frame, fresh)
        with patch("vision.classifier.CAMERA_TIMEOUT", 0.01):
            with self.assertRaises(TimeoutError):
                RealClassifier(lambda: None).classify(Event())

    def test_classification_sends_only_two_fresh_cropped_images_and_schema(self):
        frame = np.zeros((80, 96, 3), dtype=np.uint8)
        classifier = RealClassifier(lambda: frame, "local-vision")
        with patch("vision.classifier.request_model", return_value=reply("tissue", "clear")) as api:
            self.assertEqual(classifier.classify(Event()).label, Label.TISSUE)
        request = api.call_args.args[0]
        self.assertEqual(request["model"], "local-vision")
        self.assertEqual(request["format"]["required"], ["object", "category", "status"])
        self.assertEqual(len(request["messages"]), 1)
        images = request["messages"][0]["images"]
        self.assertEqual(len(images), 2)
        self.assertEqual(images[0], image_payload(frame))
        png = b64decode(images[0])
        self.assertTrue(png.startswith(b"\x89PNG"))
        self.assertEqual(unpack(">II", png[16:24]), (48, 72))

    def test_cancel_local_request(self):
        cancelled = Event()
        process = Mock()

        def communicate(**kwargs):
            if kwargs:
                cancelled.set()
                raise subprocess.TimeoutExpired("curl", 0.1)
            return b"", b""

        process.communicate.side_effect = communicate
        with patch("vision.classifier.subprocess.Popen") as popen:
            popen.return_value.__enter__.return_value = process
            self.assertEqual(request_model({}, cancelled), b"")
            process.kill.assert_called_once()


    def test_semantic_categories_accept_items_beyond_the_four_examples(self):
        for name, category, expected in (
                ("white printer paper", "paper_recycling", Label.CARDBOARD),
                ("shipping box", "paper_recycling", Label.CARDBOARD),
                ("aluminum can", "containers_recycling", Label.BOTTLE),
                ("banana peel", "compost", Label.LEAVES),
                ("snack wrapper", "trash", Label.TISSUE),
        ):
            with self.subTest(name=name):
                result = classify_response(observation(name, category))
                self.assertEqual(result.label, expected)
                self.assertEqual(result.observed_object, name)
                self.assertEqual(result.category, category)

    def test_worn_clothing_is_foreground_exclusion_in_prompt_and_can_be_rejected(self):
        from vision.classifier import PROMPT

        self.assertIn("clothing being worn", PROMPT)
        result = classify_response(observation("worn shirt", "uncertain", "empty"))
        self.assertEqual(result.label, Label.UNCERTAIN)
        invalid = classify_response(observation("worn shirt", "paper_recycling", "empty"))
        self.assertEqual(invalid.reason, "invalid_model_output")

    def test_tissue_and_printer_paper_have_distinct_category_results(self):
        from vision.classifier import PROMPT

        self.assertIn("clean facial tissue", PROMPT.lower())
        self.assertIn("Color or crumpling alone", PROMPT)
        tissue = classify_response(observation("crumpled facial tissue", "trash"))
        paper = classify_response(observation("clean white printer paper", "paper_recycling"))
        unclear = classify_response(observation("white wad", "uncertain", "ambiguous"))
        self.assertEqual(tissue.label, Label.TISSUE)
        self.assertEqual(paper.label, Label.CARDBOARD)
        self.assertEqual(unclear.label, Label.UNCERTAIN)

    def test_disposable_glove_descriptions_accept_semantic_trash_result(self):
        from vision.classifier import PROMPT

        for material in ("latex", "nitrile", "disposable rubber", "single-use flexible plastic"):
            self.assertIn(material, PROMPT)
        for name in (
                "disposable glove", "latex glove", "nitrile glove",
                "rubber disposable glove", "single-use plastic glove",
        ):
            with self.subTest(name=name):
                result = classify_response(observation(name, "trash"))
                self.assertEqual(result.category, "trash")
                self.assertEqual(result.label, Label.TISSUE)
                self.assertEqual(result.observed_object, name)

    def test_unclear_glove_image_remains_uncertain(self):
        result = classify_response(observation("possibly a glove", "uncertain", "ambiguous"))
        self.assertEqual(result.label, Label.UNCERTAIN)
        self.assertEqual(result.reason, "ambiguous")

    def test_prompt_distinguishes_held_items_from_gloves_on_the_holder(self):
        from vision.classifier import PROMPT

        self.assertIn("anything worn on the hand holding the item", PROMPT)
        self.assertIn("finger shapes and cuff", PROMPT)
        self.assertIn("molded body, neck", PROMPT)
        self.assertIn("describe it as a vegetable leaf", PROMPT)
        self.assertIn("ordinary tree leaf, use leaf", PROMPT)
        for name, category in (
                ("clear water bottle", "containers_recycling"),
                ("lettuce leaves", "compost"),
                ("disposable glove", "trash"),
        ):
            with self.subTest(name=name):
                self.assertEqual(classify_response(observation(name, category)).category,
                                 category)
