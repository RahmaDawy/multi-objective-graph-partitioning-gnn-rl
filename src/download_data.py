"""Download the SNAP email-Eu-core graph (used as an extra real-world test graph) into data/raw/.

    python src/download_data.py

Source: https://snap.stanford.edu/data/email-Eu-core.html
If the download fails (no internet, firewall), download
https://snap.stanford.edu/data/email-Eu-core.txt.gz by hand and put it in data/raw/ without
renaming it.
"""
import os
import sys
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from graphs import RAW_DIR, SNAP_PAGE, SNAP_URL, snap_email_eu_core, snap_path  # noqa: E402


def main():
    os.makedirs(RAW_DIR, exist_ok=True)
    if snap_path() is None:
        path = os.path.join(RAW_DIR, "email-Eu-core.txt.gz")
        print(f"downloading {SNAP_URL} ...", flush=True)
        try:
            urllib.request.urlretrieve(SNAP_URL, path + ".part")
            os.replace(path + ".part", path)
        except Exception as e:  # network errors vary by system
            if os.path.exists(path + ".part"):
                os.remove(path + ".part")
            print(f"Download failed ({e}).\nDownload {SNAP_URL} by hand (page: {SNAP_PAGE}) "
                  f"and put it in {os.path.abspath(RAW_DIR)}")
            sys.exit(1)
    else:
        print("already present:", snap_path())
    G = snap_email_eu_core()
    print(f"email-Eu-core ready: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges "
          "(undirected, largest connected component)")


if __name__ == "__main__":
    main()
