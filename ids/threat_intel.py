"""
Threat intelligence: severity tiers and MITRE ATT&CK mapping per attack class.

Kept apart from the web layer so the mapping can be reused and tested without
starting a Flask app.
"""

SEVERITY_MAP = {
    "Normal": {"level": "INFO", "score": 0, "color": "#22c55e"},
    "DoS":    {"level": "HIGH", "score": 8, "color": "#ef4444"},
    "Probe":  {"level": "MEDIUM", "score": 5, "color": "#f97316"},
    "R2L":    {"level": "CRITICAL", "score": 9, "color": "#dc2626"},
    "U2R":    {"level": "CRITICAL", "score": 10, "color": "#7c2d12"},
}

MITRE_MAPPING = {
    "DoS": {
        "tactic": "Impact",
        "technique": "T1499 - Endpoint Denial of Service",
        "sub_techniques": [
            "T1499.001 - OS Exhaustion Flood",
            "T1499.002 - Service Exhaustion Flood",
        ],
        "description": (
            "Adversary attempts to deny availability of a service by "
            "exhausting resources."
        ),
        "mitigation": "Rate limiting, traffic filtering, CDN/DDoS protection",
    },
    "Probe": {
        "tactic": "Reconnaissance",
        "technique": "T1046 - Network Service Discovery",
        "sub_techniques": [
            "T1595.001 - Scanning IP Blocks",
            "T1595.002 - Vulnerability Scanning",
        ],
        "description": "Adversary probes network to discover services and vulnerabilities.",
        "mitigation": "Network segmentation, IDS/IPS rules, honeypots",
    },
    "R2L": {
        "tactic": "Initial Access",
        "technique": "T1078 - Valid Accounts / T1110 - Brute Force",
        "sub_techniques": [
            "T1110.001 - Password Guessing",
            "T1110.003 - Password Spraying",
            "T1078.003 - Local Accounts",
        ],
        "description": "Adversary gains unauthorized remote access via credential attacks.",
        "mitigation": "MFA, account lockout policies, credential monitoring",
    },
    "U2R": {
        "tactic": "Privilege Escalation",
        "technique": "T1068 - Exploitation for Privilege Escalation",
        "sub_techniques": [
            "T1068 - Buffer Overflow",
            "T1548.001 - Setuid and Setgid",
        ],
        "description": "Adversary escalates from user to root/admin privileges.",
        "mitigation": "Patch management, least privilege, application whitelisting",
    },
    "Normal": {
        "tactic": "N/A",
        "technique": "N/A",
        "sub_techniques": [],
        "description": "Legitimate network activity.",
        "mitigation": "N/A",
    },
}


def severity_for(attack_class):
    """Severity record for a predicted class, defaulting to the benign tier."""
    return SEVERITY_MAP.get(attack_class, SEVERITY_MAP["Normal"])


def mitre_for(attack_class):
    """MITRE ATT&CK record for a predicted class, or None if unmapped."""
    return MITRE_MAPPING.get(attack_class)
