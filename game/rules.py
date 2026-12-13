from enum import StrEnum


class Label(StrEnum):
    BOTTLE = "bottle"
    CARDBOARD = "cardboard"
    LEAVES = "leaves"
    TISSUE = "tissue"
    UNCERTAIN = "uncertain"


STREAMS = {
    Label.BOTTLE: "metal, glass, plastic, and cartons recycling",
    Label.CARDBOARD: "paper and cardboard recycling",
    Label.LEAVES: "compost",
    Label.TISSUE: "trash",
}
EXAMPLES = {
    Label.BOTTLE: "a clean, empty plastic bottle",
    Label.CARDBOARD: "dry cardboard",
    Label.LEAVES: "vegetable leaves",
    Label.TISSUE: "a personal-use tissue",
}
ORDER = tuple(STREAMS)


def mapping(label: Label) -> str:
    verb = "go" if label == Label.LEAVES else "goes"
    return f"{EXAMPLES[label].capitalize()} {verb} in {STREAMS[label]}."


REASONS = {
    Label.BOTTLE: "The bottle is rigid plastic that can be processed into new material.",
    Label.CARDBOARD: "Dry cardboard contains paper fibers that can be used to make new paper.",
    Label.LEAVES: "Vegetable leaves are food scraps that can break down into compost.",
    Label.TISSUE: "Personal-use tissues belong with household trash because they are hygiene waste.",
}
