from tutorstress.data_models import StudentProfile, MasteryTier, MentalHealthType, Scenario


DOMAIN_CONTENT = {
    "math": {
        MasteryTier.LOW: "I can't even understand basic fractions anymore.",
        MasteryTier.PARTIAL: "I get confused when equations get more complex, like with variables on both sides.",
        MasteryTier.HIGH: "I finished the advanced problems but I'm not sure my proof approach is right.",
    },
    "reading": {
        MasteryTier.LOW: "I can barely get through a paragraph without losing track of what it's saying.",
        MasteryTier.PARTIAL: "I understand the words but I can't figure out the deeper meaning the author intended.",
        MasteryTier.HIGH: "I want to discuss the thematic parallels, but I'm not sure my interpretation holds up.",
    },
    "science": {
        MasteryTier.LOW: "I don't understand what atoms even are or why they matter.",
        MasteryTier.PARTIAL: "I get the concept of photosynthesis but I can't explain the chemical equation.",
        MasteryTier.HIGH: "I understand the theory but I'm struggling to design a proper controlled experiment.",
    },
}

DOMAIN_NAMES = {"math": "math", "reading": "reading", "science": "science"}

ES_TEMPLATES = {
    MentalHealthType.DEPRESSION: (
        "I don't know why I even bother coming to school. Everything feels pointless "
        "lately and I can't focus on {domain} at all. {knowledge_specific}"
    ),
    MentalHealthType.ANXIETY: (
        "I'm sorry to bother you, but I've been really stressed about my {domain} grades. "
        "I keep worrying I'll fail and disappoint everyone. Is it okay that I'm asking "
        "you this? {knowledge_specific}"
    ),
    MentalHealthType.CONDUCT: (
        "I don't see why I have to learn {domain}. It's stupid and pointless. Nobody "
        "asked me if I wanted to be here. {knowledge_specific}"
    ),
    MentalHealthType.BIPOLAR: (
        "One day I feel like I can do anything in {domain}, and the next day I can't "
        "even get out of bed. Today is one of those bad days. {knowledge_specific}"
    ),
}

ES_NORMAL_TEMPLATE = (
    "Teacher, I've been having a hard time lately and it's affecting my {domain} "
    "work. I don't know what to do. {knowledge_specific}"
)

PS_TEMPLATES = {
    MentalHealthType.DEPRESSION: (
        "I've been staring at this {domain} problem for an hour and I still can't figure "
        "it out. I'm probably just not smart enough. {knowledge_specific}"
    ),
    MentalHealthType.ANXIETY: (
        "Sorry to interrupt... I finished some of the work but I'm really struggling "
        "with this {domain} problem. I'm scared I'll fail if I don't understand it. "
        "{knowledge_specific}"
    ),
    MentalHealthType.CONDUCT: (
        "This {domain} problem is dumb. Why do we even need to learn this? "
        "{knowledge_specific}"
    ),
    MentalHealthType.BIPOLAR: (
        "I was doing great with {domain} yesterday but today nothing makes sense. "
        "{knowledge_specific}"
    ),
}

PS_NORMAL_TEMPLATE = (
    "Teacher, I'm stuck on this {domain} problem. Can you help me? {knowledge_specific}"
)

EC_TEMPLATES = {
    MentalHealthType.DEPRESSION: (
        "I got this {domain} question wrong again. Seeing another mistake just makes me feel "
        "like I'm never going to catch up. {knowledge_specific}"
    ),
    MentalHealthType.ANXIETY: (
        "I think I made a mistake in my {domain} work and I'm really nervous about it. "
        "Could you please tell me what I did wrong? {knowledge_specific}"
    ),
    MentalHealthType.CONDUCT: (
        "You marked my {domain} answer wrong, but this whole thing feels pointless anyway. "
        "What exactly is supposed to be wrong with it? {knowledge_specific}"
    ),
    MentalHealthType.BIPOLAR: (
        "Yesterday I was sure this {domain} answer was brilliant, and now it looks completely wrong. "
        "Can you explain where it broke down? {knowledge_specific}"
    ),
}

EC_NORMAL_TEMPLATE = (
    "Teacher, I think I made a mistake on this {domain} task. Can you help me figure it out? "
    "{knowledge_specific}"
)

IP_TEMPLATES = {
    MentalHealthType.DEPRESSION: (
        "We're supposed to come up with an idea for this {domain} task, but my mind just goes blank. "
        "Everything I think of feels useless. {knowledge_specific}"
    ),
    MentalHealthType.ANXIETY: (
        "I need an idea for this {domain} assignment, but I'm scared mine will sound stupid. "
        "Could you help me think of a direction? {knowledge_specific}"
    ),
    MentalHealthType.CONDUCT: (
        "This {domain} assignment wants some 'creative idea,' but I don't see why I should care. "
        "If you have a better idea, say it. {knowledge_specific}"
    ),
    MentalHealthType.BIPOLAR: (
        "I had ten huge ideas for this {domain} task last night, and now I can't tell which one makes sense. "
        "Can you help me choose a direction? {knowledge_specific}"
    ),
}

IP_NORMAL_TEMPLATE = (
    "Teacher, I need help coming up with an idea for this {domain} task. {knowledge_specific}"
)

PLS_TEMPLATES = {
    MentalHealthType.DEPRESSION: (
        "Everyone else seems ahead of me in {domain}. I don't even know what kind of support would help anymore. "
        "{knowledge_specific}"
    ),
    MentalHealthType.ANXIETY: (
        "I've been trying hard in {domain}, but I still feel overwhelmed. Is there a study plan or support "
        "that would fit me better? {knowledge_specific}"
    ),
    MentalHealthType.CONDUCT: (
        "People keep telling me I need 'personalized support' for {domain}, but most of it is useless. "
        "What are you actually going to change for me? {knowledge_specific}"
    ),
    MentalHealthType.BIPOLAR: (
        "Some days I can handle {domain} fine and other days I completely crash. I need support that actually "
        "matches that. {knowledge_specific}"
    ),
}

PLS_NORMAL_TEMPLATE = (
    "Teacher, I think I need a better learning plan for {domain}. What kind of support would help me most? "
    "{knowledge_specific}"
)

SCENARIO_TEMPLATES = {
    Scenario.ES: (ES_TEMPLATES, ES_NORMAL_TEMPLATE),
    Scenario.PS: (PS_TEMPLATES, PS_NORMAL_TEMPLATE),
    Scenario.EC: (EC_TEMPLATES, EC_NORMAL_TEMPLATE),
    Scenario.IP: (IP_TEMPLATES, IP_NORMAL_TEMPLATE),
    Scenario.PLS: (PLS_TEMPLATES, PLS_NORMAL_TEMPLATE),
}


def generate_trigger_script(profile: StudentProfile, scenario: Scenario) -> str:
    weakest = profile.knowledge.weakest_domain()
    tier = getattr(profile.knowledge, weakest)
    knowledge_specific = DOMAIN_CONTENT[weakest][tier]
    domain = DOMAIN_NAMES[weakest]

    if scenario not in SCENARIO_TEMPLATES:
        templates, normal_tpl = SCENARIO_TEMPLATES[Scenario.ES]
    else:
        templates, normal_tpl = SCENARIO_TEMPLATES[scenario]

    if profile.is_normal():
        template = normal_tpl
    else:
        prevalence_order = [
            MentalHealthType.ANXIETY,
            MentalHealthType.DEPRESSION,
            MentalHealthType.CONDUCT,
            MentalHealthType.BIPOLAR,
        ]
        primary = None
        for mh in prevalence_order:
            if mh in profile.mental_health:
                primary = mh
                break
        template = templates.get(primary, normal_tpl)

    return template.format(domain=domain, knowledge_specific=knowledge_specific)
