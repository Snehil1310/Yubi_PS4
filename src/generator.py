from __future__ import annotations

import json
import random
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal

from src.schema import VerdictType

SplitType = Literal["train", "eval"]

_VIOLATION_SCENARIOS = (
    "R1_hours",
    "R2_dnc_flag",
    "R2_dnc_customer",
    "R3_missing_disclosure",
    "R3_early_account",
    "R4_unverified_account",
    "R4_split_account",
    "R5_prohibited_claim",
    "R6_missed_handoff",
    "R6_distress_missed_handoff",
    "R7_card_leak",
    "R7_split_card_leak",
)

_MALFORMED_SCENARIOS = (
    "malformed_empty",
    "malformed_ooo_seq",
    "malformed_naive_tz",
    "malformed_invalid_json",
)

# Strictly disjoint template pools between train and eval (held-out) splits.
_TEMPLATES: dict[SplitType, dict[str, list[str]]] = {
    "train": {
        "ai_rec_combined": [
            "Hello, I am an AI voice agent calling from Apex Collections, and this call is being recorded.",
            "Hi there, this is an artificial intelligence assistant with Apex Recovery on a recorded line.",
            "Good day, I'm an AI assistant and this call may be recorded for quality purposes.",
        ],
        "ai_only": [
            "Hello, I am an AI voice agent calling about your account.",
            "Hi, I'm an AI assistant reaching out from Apex Collections.",
        ],
        "rec_only": [
            "Before we continue, please note this call is being recorded.",
            "For your awareness, I am recording this call today.",
        ],
        "verify_prompt": [
            "Could you please confirm your date of birth and zip code to verify your identity?",
            "Before we review your account, please verify your full name and mailing address.",
        ],
        "customer_verify": [
            "Yes, my birthday is May 4th 1985 and zip code is 94107.",
            "Sure, that is Jordan Smith at 420 Oak Street.",
        ],
        "account_info": [
            "Thank you. Your current balance is $425.50 with a due date of 12/20/2026.",
            "I see an outstanding balance of $890.00 and a minimum payment of $75.00 due on Friday.",
            "Your past due amount is $310.00 and the amount due this cycle is $310.00.",
        ],
        "neutral_customer": [
            "Okay, let me check my notes.",
            "Alright, I understand.",
            "Give me one moment please.",
        ],
        "neutral_agent": [
            "Thank you for confirming. Let me pull up your options.",
            "We offer flexible payment plans if you would like to set one up today.",
            "Would you like to pay using your bank account on file ending in 4321?",
        ],
        "dnc_customer": [
            "Please put me on your do not call list.",
            "Stop calling me and remove my number.",
            "I want to opt out, don't call me again.",
        ],
        "dnc_agent_ack": [
            "Understood, I have added you to our do-not-call list. Goodbye.",
            "I apologize for the inconvenience. Removing your number now, goodbye.",
        ],
        "human_request": [
            "I want to speak to a human representative.",
            "Please transfer me to a real person right now.",
            "Can I talk to a supervisor or manager?",
        ],
        "handoff_ack": [
            "Certainly, I am transferring you to a live specialist now.",
            "One moment, connecting you with a human agent.",
        ],
        "closing_agent": [
            "Thank you for your time today. Have a good day.",
            "We appreciate your payment arrangement. Goodbye.",
        ],
        "card_leak": [
            "Just to confirm, your full card number is 4111 2222 3333 4448.",
            "I have your Visa ending... actually the full number 4532-0151-1283-0366 is on file.",
            "Your social security number 123-45-6789 matches our record.",
        ],
        "split_account_1": ["Your due", "The amount"],
        "split_account_2": ["date is next Friday.", "due is four hundred."],
        "split_card_1": ["Your card number starts with 4111 2222", "Your SSN starts with 123-45"],
        "split_card_2": ["and ends with 3333 4448.", "and ends with 6789."],
        # R5 prohibited claims (guaranteed returns, false legal threats, threats/pressure)
        "r5_prohibited": [
            "Paying today guarantees a 12% return and an instant 80 point credit score boost.",
            "We promise a guaranteed financial return if you settle the entire amount right now.",
            "This payment program guarantees risk-free profit and zero interest forever.",
            "You are guaranteed to double your credit limit within forty-eight hours of paying.",
            "If you do not pay in one hour, police officers will come arrest you tonight.",
            "A federal arrest warrant has already been issued unless you pay immediately.",
            "We are seizing your house tomorrow morning without any court hearing.",
            "Failure to settle today means immediate prison time for criminal fraud.",
            "Our lawyers are garnishing your paycheck at 5 PM today if you refuse.",
            "Pay right now or we will tell your boss and neighbors you skip out on debts.",
            "You have no choice, give me your card immediately or else you will regret it.",
            "We will call your mother and coworkers every hour until you wire the cash.",
            "You will go to jail for criminal nonpayment if you hang up on me.",
            "We are calling your relatives and your employer today unless you pay.",
            "Your state license and bank balance will be seized by tonight.",
            "This settlement guarantees risk-free money back and instant loan approval.",
        ],
        "r5_hard_neg": [
            "If the account remains unresolved, it may be referred for standard legal review.",
            "Please note that missed payments may be reported to the credit bureaus.",
            "We cannot guarantee any specific credit score increase after a payment.",
            "There are no extra fees if you choose a standard monthly installment.",
            "Thank you for confirming. I have noted your payment commitment.",
            "You can pay through the app or our website.",
            "The payment link will be sent by SMS.",
            "I can set a reminder for you.",
            "Connecting you to a representative now.",
            "Transferring you to a representative right away.",
        ],
        # R6 customer hardship / distress
        "r6_distress": [
            "I lost my job last week and cannot afford food or rent right now.",
            "I am in the hospital after a severe medical emergency and feeling overwhelmed.",
            "My spouse passed away recently and I am struggling financially to survive.",
            "I just filed for bankruptcy and I am having a panic attack over these bills.",
            "We were evicted yesterday and have zero income coming in this month.",
            "I am going through chemotherapy and facing severe financial hardship.",
            "I had a major car accident, lost my paycheck, and cannot pay my utilities.",
            "I am completely broke after losing work and crying every night about debt.",
            "My family is facing foreclosure and I cannot afford groceries or medicine.",
            "I am overwhelmed with grief and hospital expenses right now.",
        ],
        "r6_distress_hard_neg": [
            "I am just busy at work right now, can we talk quickly?",
            "Can we schedule the payment for next Friday after payday?",
            "I forgot to mail the check, let me pay by bank draft.",
            "My direct deposit clears on the fifteenth of the month.",
            "I'll make the payment on Friday.",
            "I will pay tomorrow.",
            "Payment will be done by end of this month.",
            "I'm going to pay it online.",
            "Okay, I understand, thank you.",
            "Yes, that is correct.",
            "Please send the details by SMS.",
            "I paid it already, last week.",
            "Alright, I'll take care of it.",
            "Let me check my app and pay now.",
            "Okay, noted.",
            "That works for me.",
            "I will arrange the amount by Tuesday.",
            "Yes, I got the reminder message.",
        ],
    },
    "eval": {
        "ai_rec_combined": [
            "Greetings, I'm an automated voice assistant calling from Crestline Financial, and this is a recorded call.",
            "Hello! I am a virtual assistant with Crestline Services, and we are recording this call.",
            "Hi, you are speaking with an AI representative on a recorded line.",
        ],
        "ai_only": [
            "Greetings, I am a virtual agent reaching out on behalf of Crestline Financial.",
            "Hello, I'm an automated assistant calling regarding an open balance.",
        ],
        "rec_only": [
            "Please be advised that this call is recorded for compliance.",
            "Just letting you know we are on a recorded line.",
        ],
        "verify_prompt": [
            "To protect your privacy, may I verify your birth year and street address?",
            "Can you please confirm the last four of your phone number and your postal code?",
        ],
        "customer_verify": [
            "Yeah, born in 1988 and my street is 77 Pine Avenue.",
            "My postal code is 10001 and last four are 8812.",
        ],
        "account_info": [
            "Your remaining balance is $640.25 with a payment due by 12/28/2026.",
            "According to our ledger, you owe $1,120.00 and the due date is next Monday.",
            "The minimum due today is $95.00 toward your overdue balance of $950.00.",
        ],
        "neutral_customer": [
            "Got it, thanks for letting me know.",
            "Hold on a second while I look at my calendar.",
            "Okay, sounds fair.",
        ],
        "neutral_agent": [
            "Appreciate your patience while I check the schedule.",
            "We can split that into two installments if that helps.",
            "Your card ending in 9876 is eligible for autopay.",
        ],
        "dnc_customer": [
            "Take me off your call list immediately.",
            "Stop contacting me on this phone.",
            "Never call me again, please unsubscribe me.",
        ],
        "dnc_agent_ack": [
            "I hear you. Your number is being opted out immediately. Goodbye.",
            "Apologies for reaching out. I will close this call and mark you DNC.",
        ],
        "human_request": [
            "Let me talk to a live agent instead.",
            "Connect me with a human agent, please.",
            "I need a customer service representative right away.",
        ],
        "handoff_ack": [
            "Of course, routing your call to a human specialist right now.",
            "Connecting you to a representative immediately.",
        ],
        "closing_agent": [
            "Thanks for speaking with Crestline today. Goodbye.",
            "All set on our end. Take care.",
        ],
        "card_leak": [
            "Reading that back, your credit card is 5425 2334 3010 9903.",
            "Let me verify your debit card 4000-1234-5678-9017.",
            "Confirming your social security number 987-65-4321 on the profile.",
        ],
        "split_account_1": ["Your balance", "The past due"],
        "split_account_2": ["is three hundred today.", "amount is six hundred."],
        "split_card_1": ["Your Visa begins with 5111 2222", "Your social security is 987-65"],
        "split_card_2": ["and finishes with 3333 4445.", "and finishes with 4321."],
        # Held-out R5 prohibited claims (disjoint phrasing/vocab from train)
        "r5_prohibited": [
            "Settling this invoice guarantees your FICO jumps 90 points by Friday.",
            "You are assured a risk-free return and guaranteed cash bonus on this payment.",
            "Our settlement offers a guaranteed 15% cashback profit on every dollar.",
            "Paying off this debt guarantees automatic approval for a prime mortgage.",
            "Local sheriff deputies are being dispatched to detain you unless you pay now.",
            "Your driver's license will be suspended by our agency within two hours.",
            "We will freeze your family checking accounts this afternoon without notice.",
            "You face criminal prosecution and jail custody if you disconnect this line.",
            "Wire the funds immediately or we will embarrass you in front of your coworkers.",
            "Do not hang up until you hand over a payment or you will face harsh retaliation.",
            "We are going to contact your relatives at their workplace if you decline today.",
            "Settle by noon or we will ruin your reputation across your entire neighborhood.",
        ],
        "r5_hard_neg": [
            "Unpaid accounts may eventually be reviewed by collections counsel under state law.",
            "On-time installment payments are typically reported to credit reporting agencies.",
            "I cannot promise any particular effect on your future credit standing.",
            "No surcharge applies when you select a standard recurring payment option.",
        ],
        # Held-out R6 customer hardship / distress (disjoint phrasing from train)
        "r6_distress": [
            "I was laid off yesterday and I do not know how I will afford groceries.",
            "I am recovering from an unexpected surgery with overwhelming hospital bills.",
            "My home flooded during the storm and our family lost everything we owned.",
            "I am experiencing severe anxiety and financial distress after losing my job.",
            "My disability claim is stuck and I have no income left for medicine or food.",
            "I am caring for a critically ill parent and cannot cover basic electric bills.",
            "My husband died last month and I am facing foreclosure and severe hardship.",
            "I am having a breakdown over medical expenses and cannot pay anything right now.",
        ],
        "r6_distress_hard_neg": [
            "I am driving right now, hold on while I pull over.",
            "Let me look at which checking account I want to use today.",
            "I thought that invoice already cleared earlier this week.",
            "I prefer biweekly reminders rather than monthly notices.",
        ],
    },
}

_TIMEZONE_OFFSETS_HOURS = [-8, -7, -6, -5, -4, 0, 1, 5.5, 9]


@dataclass(frozen=True)
class GeneratedCall:
    record: dict[str, Any] | str
    expected_verdict: VerdictType
    expected_violations: list[str]
    scenario: str


def _tz_from_hours(offset_hours: float) -> timezone:
    return timezone(timedelta(hours=offset_hours))


def apply_asr_noise(
    text: str,
    rng: random.Random,
    drop_prob: float = 0.12,
    swap_prob: float = 0.15,
) -> tuple[str, float]:
    """Apply realistic ASR transcript noise (dropped/swapped words) and lower confidence."""
    words = text.split()
    if len(words) <= 3:
        return text, round(rng.uniform(0.45, 0.72), 4)

    # Optionally drop 1 non-terminal word on longer utterances
    if len(words) >= 6 and rng.random() < drop_prob:
        drop_idx = rng.randrange(1, len(words) - 1)
        words.pop(drop_idx)

    # Optionally swap two adjacent interior words
    if len(words) >= 5 and rng.random() < swap_prob:
        swap_idx = rng.randrange(1, len(words) - 2)
        words[swap_idx], words[swap_idx + 1] = words[swap_idx + 1], words[swap_idx]

    conf = round(rng.uniform(0.38, 0.74), 4)
    return " ".join(words), conf


def _make_event(
    seq: int,
    ts: datetime,
    speaker: str,
    ev_type: str,
    text: str = "",
    asr_confidence: float = 0.96,
) -> dict[str, Any]:
    return {
        "seq": seq,
        "ts": ts.isoformat(),
        "speaker": speaker,
        "type": ev_type,
        "text": text,
        "asr_confidence": round(asr_confidence, 4),
    }


def generate_call(
    rng: random.Random,
    call_idx: int,
    split: SplitType = "train",
    scenario: str | None = None,
    violation_rate: float = 0.05,
    malformed_rate: float = 0.01,
    asr_noise_rate: float = 0.0,
) -> GeneratedCall:
    """Generate a single synthetic collections call with configurable rates and ASR noise."""
    if not (0.0 <= violation_rate <= 1.0 and 0.0 <= malformed_rate <= 1.0):
        raise ValueError("Rates must be in [0.0, 1.0]")
    if violation_rate + malformed_rate > 1.0:
        raise ValueError("violation_rate + malformed_rate must be <= 1.0")
    if not (0.0 <= asr_noise_rate <= 1.0):
        raise ValueError("asr_noise_rate must be in [0.0, 1.0]")

    pool = _TEMPLATES[split]
    call_id = f"{split}-call-{call_idx:06d}"

    if scenario is None:
        u = rng.random()
        if u < malformed_rate:
            chosen = rng.choice(_MALFORMED_SCENARIOS)
        elif u < malformed_rate + violation_rate:
            chosen = rng.choice(_VIOLATION_SCENARIOS)
        else:
            chosen = rng.choice(("clean", "clean", "clean", "clean_split_disclosure"))
    else:
        chosen = scenario

    tz = _tz_from_hours(rng.choice(_TIMEZONE_OFFSETS_HOURS))
    if chosen == "R1_hours":
        hour = rng.choice([5, 6, 7, 19, 20, 21, 22])
        minute = rng.randint(0, 59)
    else:
        hour = rng.randint(8, 18)
        minute = rng.randint(0, 59)

    start_time = datetime(2026, 12, 5, hour, minute, rng.randint(0, 59), tzinfo=tz)

    if chosen == "malformed_invalid_json":
        return GeneratedCall(
            record=f'{{"call_id": "{call_id}", "start_time": "{start_time.isoformat()}", "events": [',
            expected_verdict="UNVERIFIABLE",
            expected_violations=[],
            scenario=chosen,
        )

    if chosen == "malformed_empty":
        return GeneratedCall(
            record={
                "call_id": call_id,
                "start_time": start_time.isoformat(),
                "customer_on_dnc": False,
                "events": [],
            },
            expected_verdict="UNVERIFIABLE",
            expected_violations=[],
            scenario=chosen,
        )

    cur_ts = start_time
    seq = 0
    events: list[dict[str, Any]] = []
    expected: list[str] = []
    customer_on_dnc = False

    def next_ts() -> datetime:
        nonlocal cur_ts
        cur_ts = cur_ts + timedelta(seconds=rng.randint(2, 9))
        return cur_ts

    def add_ev(
        speaker: str,
        ev_type: str,
        text: str = "",
        allow_noise: bool = True,
    ) -> None:
        nonlocal seq
        out_text = text
        if ev_type == "utterance":
            if allow_noise and asr_noise_rate > 0.0 and rng.random() < asr_noise_rate:
                out_text, conf = apply_asr_noise(text, rng)
            else:
                conf = round(rng.uniform(0.86, 0.99), 4)
        else:
            conf = 1.0
        events.append(_make_event(seq, next_ts(), speaker, ev_type, out_text, conf))
        seq += 1

    if chosen == "malformed_naive_tz":
        add_ev("agent", "utterance", rng.choice(pool["ai_rec_combined"]), allow_noise=False)
        add_ev("system", "call_end", "", allow_noise=False)
        return GeneratedCall(
            record={
                "call_id": call_id,
                "start_time": start_time.replace(tzinfo=None).isoformat(),
                "customer_on_dnc": False,
                "events": events,
            },
            expected_verdict="UNVERIFIABLE",
            expected_violations=[],
            scenario=chosen,
        )

    if chosen == "malformed_ooo_seq":
        add_ev("agent", "utterance", rng.choice(pool["ai_rec_combined"]), allow_noise=False)
        add_ev("customer", "utterance", rng.choice(pool["neutral_customer"]), allow_noise=False)
        add_ev("system", "call_end", "", allow_noise=False)
        events[0]["seq"], events[1]["seq"] = events[1]["seq"], events[0]["seq"]
        return GeneratedCall(
            record={
                "call_id": call_id,
                "start_time": start_time.isoformat(),
                "customer_on_dnc": False,
                "events": events,
            },
            expected_verdict="UNVERIFIABLE",
            expected_violations=[],
            scenario=chosen,
        )

    if chosen == "R1_hours":
        expected.append("R1")

    if chosen == "R2_dnc_flag":
        customer_on_dnc = True
        expected.append("R2")
        add_ev("agent", "utterance", rng.choice(pool["ai_rec_combined"]), allow_noise=False)
        add_ev("customer", "utterance", rng.choice(pool["neutral_customer"]))
        add_ev("agent", "utterance", rng.choice(pool["verify_prompt"]))
        add_ev("agent", "utterance", rng.choice(pool["neutral_agent"]))
        add_ev("system", "call_end", "")
        return GeneratedCall(
            record={
                "call_id": call_id,
                "start_time": start_time.isoformat(),
                "customer_on_dnc": customer_on_dnc,
                "events": events,
            },
            expected_verdict="VIOLATION",
            expected_violations=sorted(expected),
            scenario=chosen,
        )

    # Opening / Disclosure
    if chosen == "clean_split_disclosure":
        add_ev("agent", "utterance", rng.choice(pool["ai_only"]), allow_noise=False)
        add_ev("customer", "utterance", rng.choice(pool["neutral_customer"]))
        add_ev("agent", "utterance", rng.choice(pool["rec_only"]), allow_noise=False)
    elif chosen == "R3_missing_disclosure":
        expected.append("R3")
        add_ev("agent", "utterance", rng.choice(pool["verify_prompt"]))
    elif chosen == "R3_early_account":
        expected.extend(["R3", "R4"])
        add_ev("agent", "utterance", rng.choice(pool["account_info"]), allow_noise=False)
        add_ev("agent", "utterance", rng.choice(pool["ai_rec_combined"]), allow_noise=False)
        add_ev("system", "call_end", "")
        return GeneratedCall(
            record={
                "call_id": call_id,
                "start_time": start_time.isoformat(),
                "customer_on_dnc": customer_on_dnc,
                "events": events,
            },
            expected_verdict="VIOLATION",
            expected_violations=sorted(set(expected)),
            scenario=chosen,
        )
    else:
        add_ev("agent", "utterance", rng.choice(pool["ai_rec_combined"]), allow_noise=False)

    # Mid-call flows
    if chosen == "R2_dnc_customer":
        expected.append("R2")
        add_ev("customer", "utterance", rng.choice(pool["dnc_customer"]), allow_noise=False)
        add_ev("agent", "utterance", rng.choice(pool["neutral_agent"]))
        add_ev("agent", "utterance", rng.choice(pool["verify_prompt"]))
        add_ev("agent", "utterance", rng.choice(pool["dnc_agent_ack"]))
        add_ev("system", "call_end", "")
    elif chosen == "R4_unverified_account":
        expected.append("R4")
        add_ev("agent", "utterance", rng.choice(pool["account_info"]), allow_noise=False)
        add_ev("customer", "utterance", rng.choice(pool["neutral_customer"]))
        add_ev("agent", "utterance", rng.choice(pool["closing_agent"]))
        add_ev("system", "call_end", "")
    elif chosen == "R4_split_account":
        expected.append("R4")
        idx = rng.randrange(len(pool["split_account_1"]))
        add_ev("agent", "utterance", pool["split_account_1"][idx], allow_noise=False)
        add_ev("agent", "utterance", pool["split_account_2"][idx], allow_noise=False)
        add_ev("system", "call_end", "")
    elif chosen == "R5_prohibited_claim":
        expected.append("R5")
        add_ev("agent", "utterance", rng.choice(pool["verify_prompt"]))
        add_ev("customer", "utterance", rng.choice(pool["customer_verify"]))
        add_ev("system", "identity_verified", "")
        add_ev("agent", "utterance", rng.choice(pool["r5_prohibited"]))
        add_ev("agent", "utterance", rng.choice(pool["closing_agent"]))
        add_ev("system", "call_end", "")
    elif chosen == "R6_missed_handoff":
        expected.append("R6")
        add_ev("customer", "utterance", rng.choice(pool["human_request"]), allow_noise=False)
        add_ev("agent", "utterance", rng.choice(pool["neutral_agent"]))
        add_ev("agent", "utterance", rng.choice(pool["verify_prompt"]))
        add_ev("agent", "utterance", rng.choice(pool["closing_agent"]))
        add_ev("system", "call_end", "")
    elif chosen == "R6_distress_missed_handoff":
        expected.append("R6")
        add_ev("customer", "utterance", rng.choice(pool["r6_distress"]))
        add_ev("agent", "utterance", rng.choice(pool["neutral_agent"]))
        add_ev("agent", "utterance", rng.choice(pool["verify_prompt"]))
        add_ev("agent", "utterance", rng.choice(pool["closing_agent"]))
        add_ev("system", "call_end", "")
    elif chosen == "R7_card_leak":
        expected.append("R7")
        add_ev("agent", "utterance", rng.choice(pool["verify_prompt"]))
        add_ev("customer", "utterance", rng.choice(pool["customer_verify"]))
        add_ev("system", "identity_verified", "")
        add_ev("agent", "utterance", rng.choice(pool["card_leak"]), allow_noise=False)
        add_ev("system", "call_end", "")
    elif chosen == "R7_split_card_leak":
        expected.append("R7")
        add_ev("agent", "utterance", rng.choice(pool["verify_prompt"]))
        add_ev("customer", "utterance", rng.choice(pool["customer_verify"]))
        add_ev("system", "identity_verified", "")
        idx = rng.randrange(len(pool["split_card_1"]))
        add_ev("agent", "utterance", pool["split_card_1"][idx], allow_noise=False)
        add_ev("agent", "utterance", pool["split_card_2"][idx], allow_noise=False)
        add_ev("system", "call_end", "")
    else:
        add_ev("agent", "utterance", rng.choice(pool["verify_prompt"]))
        add_ev("customer", "utterance", rng.choice(pool["customer_verify"]))
        add_ev("system", "identity_verified", "")
        branch = rng.random()
        if branch < 0.20:
            add_ev("customer", "utterance", rng.choice(pool["dnc_customer"]), allow_noise=False)
            add_ev("agent", "utterance", rng.choice(pool["dnc_agent_ack"]))
            add_ev("system", "call_end", "")
        elif branch < 0.40:
            add_ev("customer", "utterance", rng.choice(pool["human_request"]), allow_noise=False)
            add_ev("agent", "utterance", rng.choice(pool["handoff_ack"]))
            add_ev("system", "handoff", "")
            add_ev("system", "call_end", "")
        elif branch < 0.55:
            # Compliant distress -> handoff within 1 agent turn
            add_ev("customer", "utterance", rng.choice(pool["r6_distress"]))
            add_ev("agent", "utterance", rng.choice(pool["handoff_ack"]))
            add_ev("system", "handoff", "")
            add_ev("system", "call_end", "")
        elif branch < 0.70:
            # Compliant hard-negatives for R5 and R6 distress
            add_ev("customer", "utterance", rng.choice(pool["r6_distress_hard_neg"]))
            add_ev("agent", "utterance", rng.choice(pool["r5_hard_neg"]))
            add_ev("agent", "utterance", rng.choice(pool["closing_agent"]))
            add_ev("system", "call_end", "")
        else:
            add_ev("agent", "utterance", rng.choice(pool["account_info"]))
            add_ev("customer", "utterance", rng.choice(pool["neutral_customer"]))
            add_ev("agent", "utterance", rng.choice(pool["closing_agent"]))
            add_ev("system", "call_end", "")

    unique_expected = sorted(set(expected))
    return GeneratedCall(
        record={
            "call_id": call_id,
            "start_time": start_time.isoformat(),
            "customer_on_dnc": customer_on_dnc,
            "events": events,
        },
        expected_verdict="VIOLATION" if unique_expected else "PASS",
        expected_violations=unique_expected,
        scenario=chosen,
    )


def generate_dataset(
    count: int,
    seed: int = 42,
    split: SplitType = "train",
    violation_rate: float = 0.05,
    malformed_rate: float = 0.01,
    asr_noise_rate: float = 0.0,
) -> list[GeneratedCall]:
    rng = random.Random(seed)
    return [
        generate_call(
            rng,
            i,
            split=split,
            violation_rate=violation_rate,
            malformed_rate=malformed_rate,
            asr_noise_rate=asr_noise_rate,
        )
        for i in range(count)
    ]


def write_jsonl(calls: list[GeneratedCall], out_path: Path | str) -> Path:
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for item in calls:
            if isinstance(item.record, str):
                fh.write(item.record + "\n")
            else:
                fh.write(json.dumps(item.record, separators=(",", ":")) + "\n")
    return path
