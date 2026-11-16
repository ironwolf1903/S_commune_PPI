"""Apply the small deterministic-seed extension required by the pipeline."""
import argparse
from pathlib import Path


def replace_once(path, old, new):
    text = path.read_text()
    if new in text:
        return
    if text.count(old) != 1:
        raise ValueError(f"Upstream source changed; cannot safely patch {path}: {old!r}")
    path.write_text(text.replace(old, new))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source")
    args = parser.parse_args()
    root = Path(args.source)
    replace_once(root / "main.py",
                 "    use_multimer = config.use_multimer\n",
                 "    use_multimer = config.use_multimer\n    seed = int(getattr(config, 'seed', 0))\n")
    replace_once(root / "main.py",
                 "                           use_multimer=use_multimer)\n",
                 "                           use_multimer=use_multimer,\n                           seed=seed)\n")
    replace_once(root / "colabdock" / "model.py",
                 "                 use_multimer=False) -> None:\n",
                 "                 use_multimer=False,\n                 seed=0) -> None:\n")
    replace_once(root / "colabdock" / "model.py",
                 "        self.use_multimer=use_multimer\n",
                 "        self.use_multimer=use_multimer\n        self.seed = int(seed)\n")
    replace_once(root / "colabdock" / "docking.py",
                 "        af_model.restart(seq=af_model.seq_init)\n",
                 "        af_model.restart(seq=af_model.seq_init, seed=self.seed + iepoch)\n")


if __name__ == "__main__":
    main()
