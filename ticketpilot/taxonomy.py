"""Maps the 77 fine-grained Banking77 intents onto helpdesk queues and priorities.

A real support desk does not route to 77 places. Tickets go to a handful of
teams, and some issues (a stolen card, a payment the customer does not
recognise) must jump the line. This module encodes that business logic so the
classifier output can drive routing, SLAs and escalation.
"""
from __future__ import annotations

QUEUES = {
    "cards": "Cards & Delivery",
    "payments": "Card Payments",
    "transfers": "Transfers",
    "top_up": "Top-ups",
    "cash_atm": "Cash & ATM",
    "fx_fees": "Exchange & Fees",
    "account": "Account & Verification",
    "fraud": "Fraud & Security",
}

# intent -> queue key
INTENT_QUEUE: dict[str, str] = {
    # cards
    "activate_my_card": "cards", "age_limit": "account", "apple_pay_or_google_pay": "cards",
    "card_about_to_expire": "cards", "card_arrival": "cards", "card_delivery_estimate": "cards",
    "card_linking": "cards", "card_not_working": "cards", "change_pin": "cards",
    "contactless_not_working": "cards", "disposable_card_limits": "cards",
    "get_disposable_virtual_card": "cards", "get_physical_card": "cards",
    "getting_spare_card": "cards", "getting_virtual_card": "cards", "order_physical_card": "cards",
    "pin_blocked": "cards", "virtual_card_not_working": "cards", "visa_or_mastercard": "cards",
    "supported_cards_and_currencies": "cards", "card_acceptance": "cards",
    # card payments
    "declined_card_payment": "payments", "pending_card_payment": "payments",
    "reverted_card_payment?": "payments", "Refund_not_showing_up": "payments",
    "request_refund": "payments", "transaction_charged_twice": "payments",
    "extra_charge_on_statement": "payments",
    # transfers
    "balance_not_updated_after_bank_transfer": "transfers", "beneficiary_not_allowed": "transfers",
    "cancel_transfer": "transfers", "declined_transfer": "transfers", "failed_transfer": "transfers",
    "pending_transfer": "transfers", "receiving_money": "transfers",
    "transfer_into_account": "transfers", "transfer_not_received_by_recipient": "transfers",
    "transfer_timing": "transfers",
    # top-ups
    "automatic_top_up": "top_up", "pending_top_up": "top_up", "top_up_by_cash_or_cheque": "top_up",
    "top_up_failed": "top_up", "top_up_limits": "top_up", "top_up_reverted": "top_up",
    "topping_up_by_card": "top_up", "verify_top_up": "top_up",
    "balance_not_updated_after_cheque_or_cash_deposit": "top_up",
    # cash & ATM
    "atm_support": "cash_atm", "card_swallowed": "cash_atm", "declined_cash_withdrawal": "cash_atm",
    "pending_cash_withdrawal": "cash_atm", "wrong_amount_of_cash_received": "cash_atm",
    # exchange & fees
    "card_payment_fee_charged": "fx_fees", "card_payment_wrong_exchange_rate": "fx_fees",
    "cash_withdrawal_charge": "fx_fees", "exchange_charge": "fx_fees", "exchange_rate": "fx_fees",
    "exchange_via_app": "fx_fees", "fiat_currency_support": "fx_fees",
    "top_up_by_bank_transfer_charge": "fx_fees", "top_up_by_card_charge": "fx_fees",
    "transfer_fee_charged": "fx_fees", "wrong_exchange_rate_for_cash_withdrawal": "fx_fees",
    # account & verification
    "country_support": "account", "edit_personal_details": "account", "passcode_forgotten": "account",
    "terminate_account": "account", "unable_to_verify_identity": "account",
    "verify_my_identity": "account", "verify_source_of_funds": "account",
    "why_verify_identity": "account",
    # fraud & security
    "card_payment_not_recognised": "fraud", "cash_withdrawal_not_recognised": "fraud",
    "compromised_card": "fraud", "direct_debit_payment_not_recognised": "fraud",
    "lost_or_stolen_card": "fraud", "lost_or_stolen_phone": "fraud",
}

# Intents that put money or account access at risk. These always go to a human.
CRITICAL = {
    "lost_or_stolen_card", "lost_or_stolen_phone", "compromised_card",
    "card_payment_not_recognised", "cash_withdrawal_not_recognised",
    "direct_debit_payment_not_recognised",
}
# Money is missing or stuck: the customer needs an answer the same day.
HIGH = {
    "card_swallowed", "wrong_amount_of_cash_received", "transaction_charged_twice",
    "transfer_not_received_by_recipient", "failed_transfer", "top_up_failed",
    "top_up_reverted", "Refund_not_showing_up", "pin_blocked",
    "balance_not_updated_after_bank_transfer",
    "balance_not_updated_after_cheque_or_cash_deposit", "declined_cash_withdrawal",
    "unable_to_verify_identity", "extra_charge_on_statement",
}
# Hours to first response, per priority.
SLA_HOURS = {"critical": 1, "high": 4, "normal": 24}


def queue_for(intent: str) -> str:
    return INTENT_QUEUE[intent]


def priority_for(intent: str) -> str:
    if intent in CRITICAL:
        return "critical"
    if intent in HIGH:
        return "high"
    return "normal"


def humanize(intent: str) -> str:
    return intent.rstrip("?").replace("_", " ").capitalize()
