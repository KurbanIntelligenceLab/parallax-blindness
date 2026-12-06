"""n1_tables.py (unchanged code) with VGGT-Omega appended as the eighth model. The model list is the only change: the
seven models keep their order, so the bootstrap draws (one default_rng(0) stream, consumed model by model) and every
number of the seven models are the same as in n1_tables.py's own run; VGGT-Omega's rows use the draws that follow.
Usage: n1_tables_omega.py --rows 'DIR/*.jsonl' --out DIR [--split test]"""
import n1_tables

n1_tables.MODELS = n1_tables.MODELS + ["vggt_omega"]

if __name__ == "__main__":
    n1_tables.main()
