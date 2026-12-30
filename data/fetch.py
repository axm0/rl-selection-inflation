#!/usr/bin/env python3
"""Download the public datasets at the revisions used in the paper and check them against the manifests.

    python data/fetch.py                 # ARLBench and Risk-Aware ARLBench (about 116 MB): all that verify/verify_paper.py needs
    python data/fetch.py --raw           # also dataset_raw/ of Risk-Aware ARLBench (22 files, 7 MB), for pilots/rev13_restored.py
    python data/fetch.py --check-only    # only check files already present against the manifests (add --raw to include dataset_raw/)

Files go to $DATA_DIR if it is set, otherwise to <repository>/data. Nothing is bundled with the repository:
each dataset stays under its own licence (see THIRD_PARTY.md).

RL-1   ARLBench landscapes            huggingface.co/datasets/autorl-org/arlbench
       revision b23ab1c4ccbd9a7366561a3de4c61ceca6f8a13c, files landscapes/*.csv (42 files, 109 MB), BSD 3-Clause;
       manifest MANIFEST.rl1.sha256
RL-2   Risk-Aware ARLBench dataset    huggingface.co/datasets/autorl-org/Risk-aware_ARLbench
       revision 1fc86f3d8c71f0b71a70989805ccba9391cf7542, files dataset/*.csv (22 files, 6.8 MB) and README.md,
       CC BY-SA 4.0; manifest MANIFEST.rl2.sha256
RL-2 raw   dataset_raw/*.csv of the same repository and revision (22 files, 7.0 MB); manifest MANIFEST.rl2raw.sha256.
       Needed only by pilots/rev13_restored.py and by the last block of seed_semantics/seed_ties_perm.py.

Not fetched by this script (needed only for the scripts named in docs/reproducing.md, not for the verification kit):
RL-3   HPO-RL-Bench data              huggingface.co/datasets/gresashala/HPO-RL-Bench-data
       revision 82be25c97b2fe7f4af4557cb13f7cceee4b96413, about 80 GB on disk in about 370,000 files; MIT according to the
       benchmark's paper, no licence file in the hub repository.
       See docs/reproducing.md for the download command; no per-file manifest is shipped.
TaskSet                               about 9 GB in 1,162 .npz files and tasks.json. The copy that was used has no
                                      recorded download source (see docs/reproducing.md, Limits);
                                      MANIFEST.taskset.sha256 lists the hashes of the .npz files.

Only the standard library is used. The download path was run against the live hub on 2026-12-26.
"""
import hashlib, os, sys, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.abspath(os.environ.get("DATA_DIR") or HERE)
SOURCES = [  # (manifest, local sub-directory, repository, revision)
    ("MANIFEST.rl1.sha256", "arlbench", "autorl-org/arlbench", "b23ab1c4ccbd9a7366561a3de4c61ceca6f8a13c"),
    ("MANIFEST.rl2.sha256", "risk_arlbench", "autorl-org/Risk-aware_ARLbench", "1fc86f3d8c71f0b71a70989805ccba9391cf7542"),
]
RAW = ("MANIFEST.rl2raw.sha256", "risk_arlbench", "autorl-org/Risk-aware_ARLbench", "1fc86f3d8c71f0b71a70989805ccba9391cf7542")   # with --raw


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""): h.update(block)
    return h.hexdigest()


def main():
    check_only = "--check-only" in sys.argv; bad = 0
    for manifest, sub, repo, rev in SOURCES + ([RAW] if "--raw" in sys.argv else []):
        for line in open(os.path.join(HERE, manifest)):
            digest, rel = line.split(); assert rel.startswith(sub + "/"), rel
            dst = os.path.join(DATA, rel); inner = rel[len(sub) + 1:]
            if not os.path.exists(dst):
                if check_only: print("MISSING ", rel); bad += 1; continue
                url = f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{inner}"
                os.makedirs(os.path.dirname(dst), exist_ok=True); print("fetching", url, flush=True)
                urllib.request.urlretrieve(url, dst + ".part"); os.replace(dst + ".part", dst)
            if sha256(dst) != digest: print("MISMATCH", rel, "(delete this file and run again)"); bad += 1
    print(f"{'FAILED' if bad else 'OK'}: {bad} missing or mismatching files; data directory {'$DATA_DIR' if os.environ.get('DATA_DIR') else '<repository>/data'}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
