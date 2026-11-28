"""Cross-agent document-cache sharing for the baseline Planner-Actor-Critic pipeline.

The three agents receive the same task text (passages + question) but different role prompts in front of it.
The first call of a sample (Planner) prefills the document normally and keeps its cache as the donor;
later calls (Actor, Critic) prefill only their own role prompt and reuse the donor's document cache.
"""
