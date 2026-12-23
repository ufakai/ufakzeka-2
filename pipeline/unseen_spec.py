"""Unseen Turkish maths check: the same specifications and code checks as maths_spec, with other seeds, written and
re-solved by a different LLM than the one that wrote our generated training data (set GEN_REPO for gen_run). One shard of 1,000 specifications;
about 300 kept problems are drawn from it after the pass against the training rows. Never used for training."""
import maths_spec as M0

VERSION = "maths_unseen_v1"
SHARD = 1000
M0.VERSION = VERSION  # maths_spec.spec seeds from its VERSION at call time, so these are other problems
GEN_SYS, SCHEMA = M0.GEN_SYS, M0.SCHEMA
spec, gen_prompt, parse_gen, check_gen = M0.spec, M0.gen_prompt, M0.parse_gen, M0.check_gen
solve_prompt, parse_answer, close, row = M0.solve_prompt, M0.parse_answer, M0.close, M0.row


def n_shards():
    return 1
