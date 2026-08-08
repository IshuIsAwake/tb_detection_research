#!/usr/bin/env python3
"""
Populates the Contents, List of Figures and List of Tables fields in
thesis_draft.docx.

    python3 update_fields.py [path/to/thesis_draft.docx]

── Why this exists ───────────────────────────────────────────────────────────
build_docx.js emits those three lists as real Word TOC fields. A field carries
its instruction, not its result, so a freshly built .docx shows three empty
headings until something computes them. Word does this on open (the fields are
written with w:dirty), but the file as it sits on disk — and any PDF made from
it with LibreOffice — is blank there.

This script drives a headless LibreOffice over UNO to compute the entries and
write them back, so the shipped file is correct without anyone opening Word.
The fields stay live fields: Word will still refresh them on open.

⚠ Run it AFTER `node build_docx.js`, every time. A rebuild overwrites the file
and the lists go empty again.

⚠ Uses the SYSTEM python3, not the ai_env conda python — `uno` ships with the
distribution's LibreOffice packages and is not installed in the conda env.
"""

import os
import subprocess
import sys
import time

import uno
from com.sun.star.beans import PropertyValue

PORT = 2002
CONNECT = f"socket,host=127.0.0.1,port={PORT};urp;StarOffice.ComponentContext"


def start_soffice():
    """Launch a headless LibreOffice listening on PORT, in its own profile.

    The separate -env:UserInstallation profile matters: if the user has a normal
    LibreOffice running, a second instance silently reuses that process and
    ignores --accept, so the connect loop below would hang until timeout.
    """
    return subprocess.Popen(
        [
            "soffice",
            "--headless",
            "--norestore",
            "--nolockcheck",
            "--nodefault",
            f"--accept={CONNECT[:-len(';StarOffice.ComponentContext')]}",
            "-env:UserInstallation=file:///tmp/lo_update_fields_profile",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def connect(timeout=60):
    ctx = uno.getComponentContext()
    resolver = ctx.ServiceManager.createInstanceWithContext(
        "com.sun.star.bridge.UnoUrlResolver", ctx
    )
    deadline = time.time() + timeout
    while True:
        try:
            return resolver.resolve(f"uno:{CONNECT}")
        except Exception:
            if time.time() > deadline:
                raise RuntimeError("could not connect to headless LibreOffice")
            time.sleep(0.5)


def prop(name, value):
    p = PropertyValue()
    p.Name, p.Value = name, value
    return p


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "thesis_draft.docx"
    )
    path = os.path.abspath(path)
    if not os.path.exists(path):
        sys.exit(f"not found: {path}  (run `node build_docx.js` first)")

    proc = start_soffice()
    try:
        remote = connect()
        desktop = remote.ServiceManager.createInstanceWithContext(
            "com.sun.star.frame.Desktop", remote
        )
        doc = desktop.loadComponentFromURL(
            uno.systemPathToFileUrl(path), "_blank", 0,
            (prop("Hidden", True), prop("UpdateDocMode", 3)),
        )
        try:
            # Order matters. refresh() resolves page-number fields, but an index
            # can only be paginated once the text around it is laid out, so the
            # indexes are updated first and then everything is refreshed again.
            indexes = doc.getDocumentIndexes()
            for i in range(indexes.getCount()):
                indexes.getByIndex(i).update()
            doc.refresh()
            for i in range(indexes.getCount()):
                indexes.getByIndex(i).update()

            names = [indexes.getByIndex(i).Name for i in range(indexes.getCount())]
            print(f"updated {indexes.getCount()} indexes: {', '.join(names)}")

            # store() keeps the filter the document was loaded with, so this stays
            # a .docx rather than silently becoming an .odt.
            doc.store()
        finally:
            doc.close(False)
    finally:
        proc.terminate()
        proc.wait(timeout=30)

    print(f"wrote {path}")


if __name__ == "__main__":
    main()
