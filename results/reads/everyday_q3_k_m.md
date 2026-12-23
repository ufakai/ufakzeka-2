# Blind read of 300 everyday Turkish conversations (AI readers; not a human rating)

== q3_k_m_qad (n 300/300/300): wins/ties/losses vs old: p1 106/114/80, p2 109/105/86, greedy 95/121/84; same verdict both sampled passes 257/300 (both challenger 95, both old 72)
  copied_previous          challenger/old % p1     1.7/8.3 p2     2.0/8.0 greedy    1.3/12.0
  ignored_instruction      challenger/old % p1   13.3/16.0 p2   12.0/18.3 greedy   13.7/21.7
  awkward_turkish          challenger/old % p1   14.7/19.3 p2   11.0/19.0 greedy     9.0/8.3
  wrong_fact               challenger/old % p1   20.0/24.0 p2   21.7/25.0 greedy   20.7/21.3
  wrong_arithmetic         challenger/old % p1     8.3/8.0 p2     8.7/8.7 greedy     8.0/8.7
  perspective_confusion    challenger/old % p1     4.3/4.0 p2     5.0/5.0 greedy     3.7/4.3
  forgot_user_facts        challenger/old % p1     6.7/6.7 p2     6.7/6.7 greedy     6.0/5.0
  repetition_loop          challenger/old % p1     0.3/1.7 p2     0.3/1.7 greedy     1.3/3.7
  code_bug                 challenger/old % p1     8.7/8.7 p2     9.3/9.0 greedy     9.7/9.3
  false_claim_own_output   challenger/old % p1     5.7/5.7 p2     4.7/4.3 greedy     3.3/4.7
  register_switch          challenger/old % p1     0.3/2.7 p2     0.7/1.7 greedy     0.3/0.7
  too_long_or_short        challenger/old % p1     3.7/3.3 p2     3.7/3.0 greedy     4.3/2.0
  GATE awkward_turkish: challenger minus old (points) p1 -4.7 p2 -8.0 greedy +0.7; old-side read-to-read gap 0.3 -> FAIL
  GATE wrong_fact: challenger minus old (points) p1 -4.0 p2 -3.3 greedy -0.7; old-side read-to-read gap 1.0 -> PASS
  GATE agreed verdicts: both challenger 95 vs both old 72 -> PASS
