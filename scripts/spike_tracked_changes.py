"""MS-1113 (spike): write AI-suggested changes into a .docx as tracked changes.

    # a sample backup procedure and its tracked version, to open in Word:
    python scripts/spike_tracked_changes.py --demo OUT_DIR

    # your own document; changes.json is a list of
    #   {"type": "insert_section", "after", "heading", "paragraphs", "heading_like"}
    #   {"type": "insert_sentence", "paragraph", "text"}
    #   {"type": "replace_sentence", "paragraph", "old", "new"}
    python scripts/spike_tracked_changes.py IN.docx OUT.docx --changes changes.json --author "Name"
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from services.word.tracked_changes import (  # noqa: E402
    InsertSection,
    InsertSentence,
    ReplaceSentence,
    apply_tracked_changes,
)

KINDS = {"insert_section": InsertSection, "insert_sentence": InsertSentence, "replace_sentence": ReplaceSentence}


def load_changes(path):
    with open(path, encoding="utf-8") as f:
        return [KINDS[item.pop("type")](**item) for item in json.load(f)]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", nargs="?")
    parser.add_argument("target", nargs="?")
    parser.add_argument("--changes")
    parser.add_argument("--author", default="DocuLens AI")
    parser.add_argument("--demo", metavar="OUT_DIR")
    args = parser.parse_args()

    if args.demo:
        from tests.test_tracked_changes import RESTORE_TEST, backup_procedure
        os.makedirs(args.demo, exist_ok=True)
        source = os.path.join(args.demo, "MLT-INF-P05 Prosedur Backup Rev 00.docx")
        with open(source, "wb") as f:
            f.write(backup_procedure())
        target = os.path.join(args.demo, "MLT-INF-P05 Prosedur Backup Rev 01 (AI changes).docx")
        changes = [
            RESTORE_TEST,
            InsertSentence("Tim Infrastruktur menjalankan backup harian.",
                           "Kepala Infrastruktur meninjau laporan backup setiap minggu."),
            ReplaceSentence("Backup disimpan selama", "Log backup diperiksa setiap bulan.",
                            "Log backup diperiksa setiap minggu dan hasilnya dicatat."),
        ]
    else:
        if not (args.source and args.target and args.changes):
            parser.error("give SOURCE TARGET --changes FILE, or --demo OUT_DIR")
        source, target, changes = args.source, args.target, load_changes(args.changes)

    with open(source, "rb") as f:
        result = apply_tracked_changes(f.read(), changes, args.author)
    with open(target, "wb") as f:
        f.write(result.docx)
    for line in result.applied:
        print("applied:", line)
    print(f"{result.revisions} revisions -> {target}")


if __name__ == "__main__":
    main()
