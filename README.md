# Selection inflation in tuned deep-RL scores

Code and results for the paper *Selection inflation in tuned deep-RL scores: measurements on public multi-seed sweeps*
([PDF](paper1/arxiv/main.pdf)).

If you try 16 hyperparameter settings on 3 seeds each and report the best one's score, that score is too high on average.
You picked it partly because its seeds were lucky. This is the winner's curse, and the paper measures how big it is in deep
RL by replaying random search on two public datasets with 580,820 recorded training runs. No new training was needed.

What we found:

- With 4 to 16 settings on 3 or 5 seeds, the median reported score is 0.3 to 1.0 of its own standard errors too high.
- Rerunning the winner on as many fresh seeds as the search used gives a slightly more accurate score in 16 or 17 of 19
  cases, and in all 19 with two more seeds. Only one of the datasets has enough seeds to test this.
- Searching harder for one method flatters it. With 16 settings against 4 on 3 seeds, the bigger search is reported ahead in
  66% of comparisons but is really ahead in 60%. On the other dataset the gap is smaller, 70% against 67%.

So: say how much you searched, and report the winner's score on fresh seeds.

![Inflation by search size](paper1/figures/paper/fig1_inflation_by_search_size.png)

## Quick start

Needs Python 3.12. No GPU.

```
python3.12 -m venv .venv && . .venv/bin/activate      # or: uv venv --python 3.12 --seed .venv
pip install -r env/requirements.txt

python verify/verify_paper.py       # checks the paper's numbers against the saved results, a few seconds
python data/fetch.py                # downloads the two main datasets, 116 MB
python verify/verify_paper.py       # same check, plus the main tables recomputed from the data, under a minute
python reproduce_main_table.py      # reruns the analysis behind Tables 2 and 3, 25 minutes (4 with --quick)
```

## What's here

| Folder | Contents |
|---|---|
| `pilots/` | the analysis scripts; their saved outputs are in `pilots/out/` |
| `second_implementation/`, `third_implementation/` | the key results computed again with separately written code |
| `seed_semantics/` | a check of whether seed numbers mean the same thing across settings |
| `verify/` | the script that checks the paper's numbers |
| `paper1/` | the paper's LaTeX source and figures |
| `data/` | the download script and file hashes |
| `docs/` | [which script makes which table](docs/reproducing.md), and a [log of reruns](docs/rerun_log.md) |

## Data and licence

The data comes from [ARLBench](https://huggingface.co/datasets/autorl-org/arlbench),
[Risk-Aware ARLBench](https://huggingface.co/datasets/autorl-org/Risk-aware_ARLbench) and
[HPO-RL-Bench](https://huggingface.co/datasets/gresashala/HPO-RL-Bench-data), which is used for one check in Appendix C.
None of it is copied here. The code is MIT; the paper and its figures are not.
Results derived from Risk-Aware ARLBench are CC BY-SA 4.0, like the dataset; see [THIRD_PARTY.md](THIRD_PARTY.md).

To cite this work, use the "Cite this repository" button or `CITATION.cff`.
