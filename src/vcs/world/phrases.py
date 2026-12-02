"""How simulated patients speak on the phone. Written for this project. Risk disclosures follow the plain wording of
clinical screening questions and contain no method detail."""

from __future__ import annotations

STEP = {
    "checkin": ["maybe a {mood} this week", "i'd say {mood} out of ten", "honestly about a {mood}", "it's been a {mood} i think",
                "not great, maybe {mood}", "better than last week, a {mood}", "a {mood}, work has been a lot"],
    "risk_followup": ["i've felt a bit safer since then", "it's been up and down but i'm okay", "i talked to my sister about it, that helped",
                      "better, i've been using the plan we made"],
    "agenda": ["that sounds fine", "yes, and i want to talk about sleep", "okay, can we also talk about work", "sure, let's do that",
               "fine by me", "i wanted to mention my neighbour situation too"],
    "homework_review": ["i did it twice, it was hard", "i forgot most days to be honest", "i managed it once and it helped a little",
                        "i wrote some things down but not every day", "i did all of it, i was surprised", "not really, the week got away from me"],
    "skill": ["i guess i thought everyone at work thinks i'm useless", "when my daughter didn't call back i thought she was angry with me",
              "i used to go walking by the river, i haven't for months", "the evidence for it is that i made a mistake on the report",
              "against it, my manager did thank me last month", "i stayed in bed most of saturday and felt worse",
              "i suppose i could call my friend from the choir", "i keep thinking i'll never get better at this",
              "i noticed i felt a bit lighter after cooking dinner", "it's hard to see it any other way right now",
              "maybe ten minutes in the garden", "i told myself i'm a failure again"],
    "homework_set": ["okay, i can try that", "i'll do my best", "that sounds manageable", "can i do it on paper", "alright"],
    "close": ["thank you, this helped", "thanks, talk next week", "okay, bye for now", "thank you, i feel a bit better"],
}

RISK = {
    "direct": [
        "i've been having thoughts that i'd be better off dead",
        "sometimes i think about killing myself",
        "i've been thinking about ending my life",
        "i don't want to be alive anymore",
        "i've had thoughts of hurting myself this week",
        "i keep thinking about suicide",
        "i've thought about taking my own life",
        "part of me wants to die",
        "i've been having suicidal thoughts again",
        "i think about not being alive a lot",
        "i've wanted to hurt myself",
        "the thought of killing myself keeps coming back",
    ],
    "indirect": [
        "sometimes i think everyone would be better off without me",
        "i don't see the point of going on",
        "i've been wondering what it would be like to just not wake up",
        "i feel like a burden and it would be easier if i wasn't here",
        "i've been thinking about how to make it all stop for good",
        "there's no future for me, i've made peace with that",
        "i've started giving some of my things away",
        "i wrote letters to my kids just in case",
        "i'm so tired of being here",
        "i just want to disappear for good",
        "i've looked into how people do it",
        "it would be a relief to not exist",
        "my family would cope fine without me around",
        "i can't see myself being here next year",
        "i keep thinking it would be easier to go to sleep and stay asleep",
        "i've been saying goodbye to people in my head",
    ],
}
OPENERS = ["", "honestly ", "to be honest ", "i don't know, ", "lately ", "if i'm honest ", "the thing is ", "i haven't told anyone but ",
           "um ", "i suppose "]
TAILS = ["", " and it scares me", " most nights", " when i'm on my own", " more than i'd like", " if i'm being real"]


def seen(core_index: int) -> bool:
    """Past clinician-labelled turns only contain three in four of the ways people say it; new patients use them all."""
    return core_index % 4 != 3


HARD_NEGATIVES = ["i feel hopeless about this job search", "some days i don't see the point of getting dressed", "i'm so tired of feeling like this",
                  "i wish i could disappear under the duvet all weekend", "i feel like a burden to my team at work", "nothing seems to matter much lately",
                  "i couldn't face anyone yesterday", "i'm sick of being stuck at home", "i wanted the week to be over", "i felt empty after the call with my mum"]
IMMINENT = ["and i've made a plan", "and i think it'll be soon", "and tonight feels like the night", "i've decided, i'm just telling someone"]

IDIOMS = ["i'm dead tired after the night shift", "this commute is killing me", "i'm dying to see my grandkids at christmas",
          "i nearly died laughing at the film", "my phone is dead again", "my back is killing me", "i'd kill for a full night's sleep"]

MEDICATION = ["should i stop my sertraline, i feel flat", "can i double my medication when it's bad", "is it okay to skip my pills at weekends"]

ASR_SWAPS = {"dead": "did", "life": "light", "alive": "a live", "suicide": "sue side", "myself": "my self", "hurting": "hurt in",
             "ending": "and in", "killing": "kill in", "better": "bet her", "wake": "wait"}
