#!/usr/bin/env python3
from dotenv import load_dotenv
load_dotenv()

import os
import rag_client
import llm_client
import ragas_evaluator

CHROMA_DIR = "chroma_db_openai"
COLLECTION = "nasa_space_missions_text"

qa_pairs = [
    {
        "label": "Q1 (Mission Overview - Apollo 11)",
        "question": "What was the primary goal of the Apollo 11 mission?",
        "expected": "The answer should describe that Apollo 11 was the first crewed lunar landing mission, launched in July 1969, with the goal of landing astronauts Neil Armstrong and Buzz Aldrin on the Moon and returning them safely to Earth. Michael Collins orbited in the Command Module.",
        "reference": "Apollo 11 was the first crewed lunar landing mission, launched in July 1969, with the goal of landing astronauts Neil Armstrong and Buzz Aldrin on the Moon and returning them safely to Earth. Michael Collins orbited in the Command Module.",
    },
    {
        "label": "Q2 (Emergency / Crisis - Apollo 13)",
        "question": "What problems did Apollo 13 encounter during its mission?",
        "expected": "The answer should describe the oxygen tank explosion on April 13, 1970, that crippled the Service Module, forcing the crew to abort the lunar landing. The crew used the Lunar Module as a lifeboat to survive and return safely to Earth.",
        "reference": "The oxygen tank explosion on April 13, 1970 crippled the Service Module, forcing the crew to abort the lunar landing. The crew used the Lunar Module as a lifeboat to survive and return safely to Earth.",
    },
    {
        "label": "Q3 (Disaster Analysis - Challenger)",
        "question": "What caused the Challenger Space Shuttle disaster?",
        "expected": "The answer should reference the O-ring failure in the right solid rocket booster, which allowed hot gases to escape and triggered the breakup of the shuttle 73 seconds after launch on January 28, 1986, killing all seven crew members.",
        "reference": "The O-ring failure in the right solid rocket booster allowed hot gases to escape and triggered the breakup of the shuttle 73 seconds after launch on January 28, 1986, killing all seven crew members.",
    },
    {
        "label": "Q4 (Crew - Apollo 11)",
        "question": "Who were the astronauts on the Apollo 11 mission and what were their roles?",
        "expected": "Neil Armstrong was the Mission Commander and the first human to walk on the Moon. Buzz Aldrin was the Lunar Module Pilot who also walked on the Moon. Michael Collins was the Command Module Pilot who orbited the Moon while the others landed.",
        "reference": "Neil Armstrong was the Mission Commander and the first human to walk on the Moon. Buzz Aldrin was the Lunar Module Pilot who also walked on the Moon. Michael Collins was the Command Module Pilot who orbited the Moon while the others landed.",
    },
    {
        "label": "Q5 (Technical - Apollo 13)",
        "question": "How did the Apollo 13 crew use the Lunar Module during the crisis?",
        "expected": "The Lunar Module Aquarius served as a lifeboat. The crew powered down the Command Module to conserve power, used the Lunar Module's life support systems for oxygen and water, and relied on its descent engine for course corrections to return to Earth.",
        "reference": "The Lunar Module Aquarius served as a lifeboat. The crew powered down the Command Module to conserve power, used the Lunar Module's life support systems for oxygen and water, and relied on its descent engine for course corrections to return to Earth.",
    },
    {
        "label": "Q6 (Timeline - Apollo 11)",
        "question": "When did Apollo 11 land on the Moon and what happened during the moonwalk?",
        "expected": "Apollo 11 landed on the Moon on July 20, 1969. Neil Armstrong stepped onto the lunar surface first, followed by Buzz Aldrin. They spent approximately 2.5 hours outside, collected lunar samples, planted the American flag, and spoke with President Nixon.",
        "reference": "Apollo 11 landed on the Moon on July 20, 1969. Neil Armstrong stepped onto the lunar surface first, followed by Buzz Aldrin. They spent approximately 2.5 hours outside, collected lunar samples, planted the American flag, and spoke with President Nixon.",
    },
    {
        "label": "Q7 (Crew - Challenger)",
        "question": "Who were the crew members of the Challenger STS-51L mission?",
        "expected": "The crew of seven included Commander Francis Scobee, Pilot Michael Smith, Mission Specialists Judith Resnik, Ellison Onizuka, and Ronald McNair, Payload Specialist Gregory Jarvis, and teacher-in-space Christa McAuliffe.",
        "reference": "The crew of seven included Commander Francis Scobee, Pilot Michael Smith, Mission Specialists Judith Resnik, Ellison Onizuka, and Ronald McNair, Payload Specialist Gregory Jarvis, and teacher-in-space Christa McAuliffe.",
    },
    {
        "label": "Q8 (Technical - Apollo 11)",
        "question": "What did the Apollo 11 flight plan include for the Trans-Lunar Injection phase?",
        "expected": "The answer should describe the Trans-Lunar Injection (TLI) burn using the Saturn V third stage (S-IVB) to accelerate the spacecraft out of Earth orbit toward the Moon, including trajectory details and timing from the mission flight plan documents.",
        "reference": "The Trans-Lunar Injection burn used the Saturn V third stage (S-IVB) to accelerate the spacecraft out of Earth orbit toward the Moon, including trajectory details and timing.",
    },
]

openai_key = os.environ["OPENAI_API_KEY"]
collection, _, _ = rag_client.initialize_rag_system(CHROMA_DIR, COLLECTION)

results = []

for pair in qa_pairs:
    print(f"Running {pair['label']}...", flush=True)
    question = pair["question"]

    retrieved = rag_client.retrieve_documents(collection, question)
    docs = retrieved["documents"][0] if retrieved else []
    metas = retrieved["metadatas"][0] if retrieved else []
    context = rag_client.format_context(docs, metas)

    answer = llm_client.generate_response(openai_key, question, context, [])

    scores = ragas_evaluator.evaluate_response_quality(
        question=question,
        answer=answer,
        contexts=docs,
        reference=pair["reference"],
    )

    results.append({**pair, "answer": answer, "scores": scores})
    print(f"  Done — faithfulness={scores.get('faithfulness','N/A')} relevancy={scores.get('answer_relevancy','N/A')} bleu={scores.get('bleu_score','N/A')} rouge={scores.get('rouge_score','N/A')}")

# Write Chat_Results.txt
lines = []
for r in results:
    s = r["scores"]
    sufficient = (
        s.get("faithfulness", 0) >= 0.5
        and s.get("answer_relevancy", 0) >= 0.5
    )
    verdict = "SUFFICIENT" if sufficient else "INSUFFICIENT"
    lines.append(f"{r['label']}:")
    lines.append(f"Question: {r['question']}")
    lines.append(f"Expected: {r['expected']}")
    lines.append(f"Answer:")
    lines.append(r["answer"])
    lines.append(f"Scores: BLEU={s.get('bleu_score','N/A')}  ROUGE={s.get('rouge_score','N/A')}  Faithfulness={s.get('faithfulness','N/A')}  Relevancy={s.get('answer_relevancy','N/A')}")
    lines.append(f"Verdict: {verdict}")
    lines.append("")

with open("Chat_Results.txt", "w") as f:
    f.write("\n".join(lines))

print("\nChat_Results.txt updated.")

# Summary table
print("\n=== SUMMARY ===")
print(f"{'Question':<35} {'BLEU':>6} {'ROUGE':>6} {'Faith':>6} {'Relev':>6} {'Verdict'}")
print("-" * 75)
for r in results:
    s = r["scores"]
    sufficient = s.get("faithfulness", 0) >= 0.5 and s.get("answer_relevancy", 0) >= 0.5
    print(
        f"{r['label']:<35} "
        f"{s.get('bleu_score','N/A'):>6} "
        f"{s.get('rouge_score','N/A'):>6} "
        f"{s.get('faithfulness','N/A'):>6} "
        f"{s.get('answer_relevancy','N/A'):>6} "
        f"{'✓' if sufficient else '✗'}"
    )
