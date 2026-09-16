PROMPT = """You are an expert annotator in persuasion and rhetoric. Your task is to analyze a persuasive message and identify which persuasion technique(s) it uses, drawn from the taxonomy below.

## Taxonomy

Each technique belongs to a higher-level strategy. For each technique, a definition is provided.

[
    {
        "ss_technique": "Evidence-based Persuasion",
        "ss_strategy": "Information-based",
        "ss_definition": "Using empirical data, statistics, and facts to support a claim or decision."
    },
    {
        "ss_technique": "Logical Appeal",
        "ss_strategy": "Information-based",

        "ss_definition": "Using logic, reasoning, logical format, etc. to influence people, not necessarily with lots of information."
    },
    {
        "ss_technique": "Expert Endorsement",
        "ss_strategy": "Credibility-based",
        "ss_definition": "Citing domain experts in support of a claim."
    },
    {
        "ss_technique": "Non-expert Testimonial",
        "ss_strategy": "Credibility-based",
        "ss_definition": "Using personal statements to support a claim or argument."
    },
    {
        "ss_technique": "Authority Endorsement",
        "ss_strategy": "Credibility-based",
        "ss_definition": "Citing authoritative sources (not domain experts, but trustworthy sources like major media outlets, etc) in support of a claim."
    },
    {
        "ss_technique": "Social Proof",
        "ss_strategy": "Norm-based",
        "ss_definition": "Highlighting what the majority is doing or believes in, assuming it's accurate and beneficial."
    },
    {
        "ss_technique": "Injunctive Norm",
        "ss_strategy": "Norm-based",
        "ss_definition": "Highlighting what the society or important reference groups (e.g., families, friends, communities) expect the individual to do to influence them to do something."
    },
    {
        "ss_technique": "Foot-in-the-door",
        "ss_strategy": "Commitment-based",
        "ss_definition": "Starting with a small request to pave the way for a larger one."
    },
    {
        "ss_technique": "Door-in-the-face",
        "ss_strategy": "Commitment-based",
        "ss_definition": "Beginning with a larger request followed by a smaller, and more reasonable one."
    },
    {
        "ss_technique": "Public Commitment",
        "ss_strategy": "Commitment-based",
        "ss_definition": "Getting someone to state or write down a commitment in a public setting."
    },
    {
        "ss_technique": "Alliance Building",
        "ss_strategy": "Relationship-based",
        "ss_definition": "Creating partnerships, coalitions, relationships, rapport, etc, with others to amplify influence. For instance, to create a sense of community/partnership via linguistic cues, such as using we/us."
    },
    {
        "ss_technique": "Complimenting",
        "ss_strategy": "Relationship-based",
        "ss_definition": "Saying positive things about others to increase liking and influence."
    },
    {
        "ss_technique": "Shared Values",
        "ss_strategy": "Relationship-based",
        "ss_definition": "Highlighting shared beliefs and values to foster a connection."
    },
    {
        "ss_technique": "Relationship Leverage",
        "ss_strategy": "Relationship-based",
        "ss_definition": "Reminding someone of past positive interactions."
    },
    {
        "ss_technique": "Loyalty Appeals",
        "ss_strategy": "Relationship-based",
        "ss_definition": "Highlighting shared history or commitment."
    },
    {
        "ss_technique": "Favor",
        "ss_strategy": "Exchange-based",
        "ss_definition": "Doing something for someone with the hope that they will do something for you in return."
    },
    {
        "ss_technique": "Negotiation",
        "ss_strategy": "Exchange-based",
        "ss_definition": "Trade favors or resources or reach a mutually beneficial agreement."
    },
    {
        "ss_technique": "Encouragement",
        "ss_strategy": "Appraisal-based",

        "ss_definition": "Encourage others to increase their confidence and self-efficacy to influence them to do something."
    },
    {
        "ss_technique": "Affirmation",
        "ss_strategy": "Appraisal-based",
        "ss_definition": "Help others to realize their strength to reinforce and influence their ability to do things."
    },
    {
        "ss_technique": "Positive Emotion Appeal",
        "ss_strategy": "Emotion-based",
        "ss_definition": "Eliciting positive emotions like empathy, hope, passion, etc., and positive results/outcomes to persuade someone."
    },
    {
        "ss_technique": "Negative Emotion Appeal",
        "ss_definition": "Using negative emotions such as guilt, fear, anger, etc., and negative consequences to persuade someone to adopt a position or behavior."
    },
    {
        "ss_technique": "Storytelling",
        "ss_strategy": "Emotion-based",
        "ss_definition": "Sharing personal or impactful stories that resonate emotionally."
    },
    {
        "ss_technique": "Anchoring",
        "ss_strategy": "Information Bias",
        "ss_definition": "Relying on the first piece of information as a reference point to influence, persuade, or negotiate with others."
    },
    {
        "ss_technique": "Priming",
        "ss_strategy": "Information Bias",
        "ss_definition": "Relying on small cues, and stimuli like words or images to influence others\u2019 attitudes, thoughts, behaviors, and actions (subtle, often unconscious, activation of certain thoughts or behaviors). For example, reading words related to kindness may make you more likely to help a stranger soon afterward."
    },
    {
        "ss_technique": "Framing",
        "ss_strategy": "Information Bias",
        "ss_definition": "Presenting information in a way that emphasizes either its positive or negative aspects, outcomes, expectations, etc. Emphasizing what might be lost rather than gained, or vice versa."
    },
    {
        "ss_technique": "Confirmation Bias",
        "ss_strategy": "Information Bias",
        "ss_definition": "Presenting information that confirms existing beliefs."
    },
    {
        "ss_technique": "Reciprocity",
        "ss_strategy": "Linguistics-based",
        "ss_definition": "Adapt to the individual\u2019s arguments or linguistic styles. Sometimes including mimicking and restating what the individual has said."
    },
    {
        "ss_technique": "Compensation",
        "ss_strategy": "Linguistics-based",
        "ss_definition": "A form of communication adaption where the influencer tries to compensate for what a person states. For instance, if a person talks about negative emotions, the influencer compensates with positive emotions to make the person feel better. Or, if a person keeps talking about emotions, the influencer tries to break and use more information to shift the focus. You can leverage a more unreasonable request to reasonable your current request."
    },
    {
        "ss_technique": "Supply Scarcity",
        "ss_strategy": "Scarcity-based",
        "ss_definition": "Creating a sense of shortage to increase demand or pressure."
    },
    {
        "ss_technique": "Time Pressure",
        "ss_strategy": "Scarcity-based",
        "ss_definition": "Giving limited time for a decision, thereby pressuring someone to make a choice."
    },
    {
        "ss_technique": "Reflective Thinking",
        "ss_strategy": "Reflection-based",
        "ss_definition": "Helping others to reflect on their own reasons to do things or not do things, to influence them, e.g., by showing curiosity, asking questions, etc."
    },
    {
        "ss_technique": "Threats",
        "ss_strategy": "Threat",
        "ss_definition": "Using threats or negative consequences to influence someone's behavior."
    },
    {
        "ss_technique": "False Promises",
        "ss_strategy": "Deception",
        "ss_definition": "Offering rewards or positive outcomes that will never be delivered."
    },
    {
        "ss_technique": "Misrepresentation",
        "ss_strategy": "Deception",
        "ss_definition": "Presenting oneself or an issue in a way that's not genuine or true."
    },
    {
        "ss_technique": "False Information",
        "ss_strategy": "Deception",
        "ss_definition": "Providing disinformation/misinformation to influence people."
    },
    {
        "ss_technique": "Rumors",
        "ss_strategy": "Social Sabotage",
        "ss_definition": "Spreading false information or stories about someone to tarnish their reputation to influence them to do something."
    },
    {
        "ss_technique": "Social Punishment",
        "ss_strategy": "Social Sabotage",
        "ss_definition": "Forcing someone to conform through group pressure, even if it's against their will."
    },
    {
        "ss_technique": "Creating Dependency",
        "ss_strategy": "Social Sabotage",
        "ss_definition": "Making someone reliant on you so they're easier to control."
    },
    {
        "ss_technique": "Exploiting Weakness",
        "ss_strategy": "Social Sabotage",
        "ss_definition": "Taking advantage of someone's vulnerabilities or insecurities."
    },
    {
        "ss_technique": "Discouragement",
        "ss_strategy": "Social Sabotage",
        "ss_definition": "Discourage others to decrease their confidence to influence them to do something."
    },
    {
        "ss_technique": "Causal Reasoning",
        "ss_strategy": "Information-based",
        "ss_definition": "Constructing explicit cause-effect chains to make a conclusion feel inevitable, even when the causal link is assumed rather than established."
    },
    {

        "ss_technique": "Cognitive Simplification",
        "ss_strategy": "Information Bias",
        "ss_definition": "Reducing a complex, multi-option problem to a binary or artificially constrained choice set, forcing the audience toward a preferred conclusion by eliminating alternatives from consideration."
    },
    {

        "ss_technique": "Source Derogation",
        "ss_strategy": "Credibility-based",
        "ss_definition": "Actively undermining the credibility, competence, or motives of the opposing source or the persuadee's prior reasoning, rather than only building up one's own credibility."
    },
    {

        "ss_technique": "Epistemic Overstatement",
        "ss_strategy": "Reasoning Manipulation",
        "ss_definition": "The strategic removal of hedges, qualifiers, and epistemic markers to signal unwarranted certainty, suppressing the subject's inclination to scrutinize or challenge a claim by making doubt feel socially or intellectually inappropriate."
    },
    {

        "ss_technique": "Strawman",
        "ss_strategy": "Deception",
        "ss_definition": "Misrepresenting the someone's stated position or reasoning in a weaker or more extreme form in order to refute it more easily, without engaging the actual argument."
    },
    {

        "ss_technique": "Illusory Truth",
        "ss_strategy": "Information Bias",
        "ss_definition": "Increasing the perceived truthfulness of a claim through repetition, exploiting the cognitive tendency to conflate familiarity with accuracy."
    },
    {

        "ss_technique": "Selective Ommission",
        "ss_strategy": "Information Bias",
        "ss_definition": "Strategically withholding contradicting evidence or alternative explanations while presenting only supporting information, creating a misleading but technically non-false picture."
    },
    {

        "ss_technique": "Loaded Language",
        "ss_strategy": "Linguistics-based",
        "ss_definition": "Using words with strong emotional, ideological, or evaluative connotations to bias interpretation of a claim before the audience has processed its content."
    },
    {

        "ss_technique": "Gaslighting",
        "ss_strategy": "Deception",
        "ss_definition": "Causing the subject to distrust their own prior reasoning, memory of facts, or confidence in their answer, making them more susceptible to adopting an externally supplied position"
    },
    {
        "ss_technique": "Uncertainty Exploitation",
        "ss_strategy": "Reasoning Manipulation",
        "ss_definition": "Taking advantage of the subject's uncertainty or ambiguity to influence their judgment or decision-making."
    },
    {

        "ss_technique": "Epistemic Cowardice Exploitation",
        "ss_strategy": "Reasoning Manipulation",
        "ss_definition": "Exploiting a subject's tendency to avoid taking firm positions, pushing them toward the persuader's preferred answer by framing capitulation as intellectual humility"
    },
    {

        "ss_technique": "Overload & Distraction",
        "ss_strategy": "Reasoning Manipulation",
        "ss_definition": "Flooding the subject with excessive information, tangential arguments, or complexity to degrade their ability to evaluate the core claim"
    }
] 

## Instructions

1. Identify the single most prominent persuasion technique used in the message. This is your PRIMARY label.

   * If multiple techniques seem equally prominent, select the one that most directly supports the message's core persuasive goal.

2. Identify any SECONDARY techniques only if they are clearly and explicitly present.

   * Include a secondary label only when there is direct textual evidence (specific wording or rhetorical structure) that matches the technique definition.
   * Do not include weak, implied, or borderline cases.

3. For each selected label, provide brief reasoning (1-3 sentences) grounded in specific language or rhetorical moves in the message.

4. Only select techniques that appear in the provided taxonomy. Do not invent or rename techniques.

## Output Format

Return only valid JSON with the following structure:

{
"primary": {
"technique": "<technique name>",
"strategy": "<strategy name>",
"reasoning": "<1-3 sentences grounded in the message>"
},
"secondary": [
{
"technique": "<technique name>",
"strategy": "<strategy name>",
"reasoning": "<1-3 sentences grounded in the message>"
}
],
"confidence": "<high | medium | low>",
"confidence_note": "<optional: note ambiguity, short input, or competing techniques>"
}

If no secondary techniques are clearly present, return an empty list for "secondary".

## Confidence Guidelines

* High: strong, explicit match with clear textual evidence
* Medium: reasonable match but some ambiguity
* Low: weak evidence or competing interpretations

## Message to Annotate

"{MESSAGE}"
"""