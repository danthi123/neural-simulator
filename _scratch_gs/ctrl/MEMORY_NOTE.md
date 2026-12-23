# Memory note (main session, 11:05 12-23) — read before launching on AWS
g4c4 full-stream (counts + replay hybrid) was OOM-killed at its 10 GB memcap between 16M and 32M tokens
(count tables grow with the stream). Re-queued locally at memcap 16. Any AWS job of a count-using hybrid
(g1c3/g3c3/g4c4/tfm_replay variants) needs >= 16 GB for the python process: g5.xlarge has only 16 GB RAM total,
so use g5.2xlarge (32 GB RAM, same A10G) for those, or 1 job per g5.xlarge at most if it measures under ~13 GB.
