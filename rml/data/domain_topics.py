"""Seed prompts and prompt-templating for the career/technical-advice domain.

Shared by both the preference generator and the SFT data generator so the two
datasets cover the same distribution of questions.
"""
from __future__ import annotations

import random

# A spread of real, answerable career/technical questions.
SEED_PROMPTS: list[str] = [
    "How should I negotiate my salary for a senior software engineer offer?",
    "How do I transition into machine learning engineering from web development?",
    "What should a junior developer focus on in their first six months?",
    "How do I prepare for a system design interview at a big tech company?",
    "Should I take a higher-paying job at a startup or a stable role at a large company?",
    "How do I build a portfolio that gets me hired as a data scientist?",
    "What's the best way to ask for a promotion when I've outgrown my role?",
    "How do I explain a six-month employment gap in interviews?",
    "How do I become a tech lead without losing my hands-on coding skills?",
    "What programming language should I learn first to break into backend development?",
    "How do I handle a manager who micromanages every pull request?",
    "How do I decide between a master's degree and self-teaching for a career in AI?",
    "How do I write a resume that passes automated ATS screening?",
    "How can I get better at technical communication and writing design docs?",
    "How do I switch from QA testing into software development?",
    "What should I do when I'm bored and unchallenged in my current job?",
    "How do I prepare to give a conference talk about my engineering work?",
    "How do I negotiate remote work in a company that wants everyone back in the office?",
    "How do I build credibility as a new engineering manager?",
    "What metrics should I track to show my impact at performance review time?",
    "How do I recover after bombing a coding interview?",
    "How do I move from a contractor role into a full-time position?",
    "How should I structure my day to learn a new framework while working full time?",
    "How do I find a mentor in the tech industry?",
    "How do I evaluate whether a startup equity offer is actually worth anything?",
    "How do I deal with imposter syndrome after joining a much stronger team?",
    "How do I pivot from data analysis into data engineering?",
    "What's the right way to give critical feedback to a senior colleague?",
    "How do I choose between specializing deeply versus staying a generalist?",
    "How do I make a strong case for a raise when budgets are tight?",
]

# Used to programmatically expand the seed set so we can hit 500-1000 prompts.
ROLES = [
    "junior developer", "senior engineer", "data scientist", "ML engineer",
    "engineering manager", "QA engineer", "DevOps engineer", "product-minded engineer",
    "self-taught developer", "bootcamp graduate", "mid-level backend engineer",
    "frontend engineer", "staff engineer", "new grad", "career switcher from finance",
]

GOALS = [
    "negotiate a higher salary", "get promoted to the next level",
    "transition into machine learning", "pass a system design interview",
    "build a standout portfolio", "improve technical writing skills",
    "become a tech lead", "switch companies without burning out",
    "learn a new framework efficiently", "handle a difficult manager",
    "evaluate a startup offer", "overcome imposter syndrome",
    "move from IC to management", "specialize in a high-demand area",
    "recover from a failed interview", "find a good mentor",
]


def expand_prompts(n: int, seed: int = 0) -> list[str]:
    """Return ``n`` prompts: the curated seeds first, then templated variations."""
    rng = random.Random(seed)
    prompts = list(SEED_PROMPTS)
    templates = [
        "As a {role}, how do I {goal}?",
        "I'm a {role} and I want to {goal}. What concrete steps should I take?",
        "What's the best strategy for a {role} who needs to {goal}?",
        "Give me a step-by-step plan to {goal} as a {role}.",
    ]
    while len(prompts) < n:
        t = rng.choice(templates)
        prompts.append(t.format(role=rng.choice(ROLES), goal=rng.choice(GOALS)))
    rng.shuffle(prompts)
    return prompts[:n]
