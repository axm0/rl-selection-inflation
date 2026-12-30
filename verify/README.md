# Checking the paper's numbers

`verify_paper.py` prints each number it checks next to the value in the paper, and exits with status 1 if any check fails.
It needs only numpy.

```
python verify/verify_paper.py                  # from the saved results; adds the data checks if the data is there
python verify/verify_paper.py --verbose        # list every check
DATA_DIR=/path/to/data python verify/verify_paper.py
```

- **Part A** (2,594 checks) recomputes the paper's numbers from the saved result files.
- **Part B** (392 checks) recomputes Tables 1 to 5 and F4, and part of Tables A3 and A4, from the downloaded data with separate code.
- **Part C** (27 checks) tests the paper's formula and simulations on artificial data with a known answer.

Some check ids use the table numbers of an earlier draft; the label beside each id has the current number.

The paper's values are typed into the script; it does not read the PDF.

This is not an independent replication. Part A can't catch an error that the saved files share with the paper, and part B
doesn't cover Section 5 or most of the appendix tables. Table A5, the search spaces, was copied from the benchmark papers
and has no script.
