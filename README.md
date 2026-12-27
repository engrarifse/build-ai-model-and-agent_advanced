# How to build an AI model and an AI agent

Two guides from the first idea to a tested, documented and monitored result. Each one starts with little code and then shows the same example with the tools of a professional team. Everything runs on a normal computer.

![The loop of an agent: question, language model, tool with guards, result, answer](docs/agent_loop.png)

| | AI model | AI agent |
|---|---|---|
| **Guide** | [AI_MODEL.md](AI_MODEL.md) | [AI_AGENT.md](AI_AGENT.md) |
| **Example** | Reads handwritten digits and gives unclear ones to a person | Answers questions about orders and starts returns |
| **Start** | [model](model): PyTorch, ONNX, FastAPI | [agent](agent): plain Python, Ollama |
| **Professional** | [model/professional](model/professional): Optuna, MLflow, quality gate, Docker, Prometheus, Grafana, Evidently | [agent/professional](agent/professional): LangGraph, approval by an employee, search with sources, MCP, DeepEval, OpenTelemetry |

I build this project step by step with the help of AI tools. The shop and all orders are invented. The digits are a public dataset.

## Model or agent?

| Question | AI model | AI agent |
|---|---|---|
| What is it? | A program that learned one task from examples | A language model that uses tools |
| What do you need? | Data with the right answers | Tools, rules and a language model |
| What does it give? | An answer, for example a number or a class | An answer and an action |
| How do you test it? | With data that it has never seen | With cases that check what it did |
| What is the typical mistake? | The test data is too similar to the training data | An important rule stands only in the instructions |

If a simple rule solves the problem, use the rule.

## What you can learn here

- How to write requirements before the training or the first instruction
- How to split data so that the test is honest. With the same data and the same simple model, a wrong split shows 98 % and an honest one 89 %
- How to train a small neural network with PyTorch, export it to ONNX and run it as a service with FastAPI
- How to write tools with guards for an agent, and the loop around the language model
- How to test an agent without a language model, and how to test the test with planted faults
- How to search for good settings, save every experiment and compare a new model with the one in use
- How to let an agent wait for the approval of an employee, also after a restart
- How to measure the search, the agent and the judge separately
- How to notice that the data has changed, before the mistakes start
- How to document both. There is an empty [model card](templates/model_card.md) and an empty [agent card](templates/agent_card.md)

## Start on Windows

Python 3.12 or newer is necessary.

The model:

```
cd model
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python train.py
python check.py
python -m pytest
```

`check.py` shows one requirement as not met. This is a real result, and the guide explains what to do then.

The agent, first without a language model:

```
cd agent
pip install pytest
python -m pytest
python check.py careful
python check.py obeys
```

With a language model on your own computer and [Ollama](https://ollama.com):

```
ollama pull qwen2.5:7b
python agent.py
python check.py
```

The professional parts have their own packages. Make a new environment for each of them:

```
cd model\professional
pip install -r requirements.txt
python tune.py
python gate.py --promote
python -m pytest
```

```
cd agent\professional
pip install -r requirements.txt
python -m pytest
python evaluate.py --standin
```

## The next step

- [ai-agent-release-gate](https://github.com/engrarifse/ai-agent-release-gate) decides with statistics if an agent is good enough for release.
- [ai-fleet-monitor](https://github.com/engrarifse/ai-fleet-monitor) watches agents and models in real use.

## Limits

- The examples are small, so you can read all the code. A real project needs more data and more cases.
- The agents are tested with stand-ins, and the client with a small server that speaks like Ollama. Results with a real language model are still missing.
- Alerts, Grafana and Jaeger are examples for the start and were not tested in a running system.
- The numbers of the model can change a little with another computer or another version of PyTorch.

Did you find a mistake, or is something not clear? Please open an issue.
