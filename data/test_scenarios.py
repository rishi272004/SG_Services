"""
Test Scenarios for Email Generation Evaluation
===============================================

10 unique input scenarios spanning diverse intents, fact patterns, and tones.
Each scenario is designed to test a different aspect of the email generator:

  1. Job interview follow-up — professional enthusiasm
  2. Client meeting request — persuasive outreach
  3. Missed deadline apology — damage control
  4. Salary negotiation — confident diplomacy
  5. Project status update — stakeholder communication
  6. New team member introduction — relationship building
  7. Vendor proposal decline — diplomatic rejection
  8. Technical docs request — urgent procurement
  9. Post-launch thank you — celebration and gratitude
 10. Support ticket escalation — firm assertiveness
"""

TEST_SCENARIOS = [
    {
        "id": 1,
        "intent": "Follow up after a job interview",
        "key_facts": [
            "Interview was on Tuesday for an AI Engineer role",
            "Discussed experience with LangChain and RAG pipelines",
            "Available to start within 2 weeks",
        ],
        "tone": "Professional and enthusiastic",
    },
    {
        "id": 2,
        "intent": "Request a meeting with a potential client",
        "key_facts": [
            "Company offers AI automation solutions",
            "Looking to discuss a 3-month pilot project",
            "Availability: any day next week",
        ],
        "tone": "Formal and persuasive",
    },
    {
        "id": 3,
        "intent": "Apologize for a missed deadline",
        "key_facts": [
            "Project report was due last Friday",
            "Reason: unexpected server outage",
            "New delivery date: this Wednesday",
        ],
        "tone": "Apologetic and professional",
    },
    {
        "id": 4,
        "intent": "Request salary negotiation discussion",
        "key_facts": [
            "Current offer is 20% below market rate",
            "3 years of relevant experience",
            "Open to discussing equity or remote flexibility",
        ],
        "tone": "Confident but respectful",
    },
    {
        "id": 5,
        "intent": "Send a project status update to stakeholders",
        "key_facts": [
            "Phase 1 completed on time",
            "Phase 2 delayed by 3 days due to API integration issues",
            "No impact expected on final delivery date",
        ],
        "tone": "Formal and reassuring",
    },
    {
        "id": 6,
        "intent": "Introduce a new team member to the client",
        "key_facts": [
            "New team member: Priya Sharma, Senior ML Engineer",
            "Priya joins the project from next Monday",
            "She has 5 years of NLP experience",
        ],
        "tone": "Warm and professional",
    },
    {
        "id": 7,
        "intent": "Decline a vendor proposal politely",
        "key_facts": [
            "Vendor submitted a cloud infrastructure proposal",
            "Decision was made to go with existing Azure setup",
            "Open to revisiting in Q3 next year",
        ],
        "tone": "Polite and diplomatic",
    },
    {
        "id": 8,
        "intent": "Request technical documentation from a vendor",
        "key_facts": [
            "Need API docs for their speech-to-text SDK",
            "Integration needed by end of month",
            "Point of contact is their dev team",
        ],
        "tone": "Formal and urgent",
    },
    {
        "id": 9,
        "intent": "Thank a client after a successful product launch",
        "key_facts": [
            "AI chatbot went live last Friday",
            "95% uptime in first 48 hours",
            "Client expressed satisfaction on a call",
        ],
        "tone": "Warm and celebratory",
    },
    {
        "id": 10,
        "intent": "Escalate an unresolved support ticket",
        "key_facts": [
            "Ticket #4821 raised 5 days ago",
            "Issue: billing discrepancy of $340",
            "No response received from standard support",
        ],
        "tone": "Firm but professional",
    },
]
