AI201 Final Project — Inside a Modern AI Brain (tiny-llm-history)
Student: Enes Onaran
Public GitHub Repository: https://github.com/quesentia/tiny-llm-history
Pretrained Weights Release: https://github.com/quesentia/tiny-llm-history/releases/tag/v1.0-checkpoints

====================================================================
WHAT IS INCLUDED IN THIS BLACKBOARD SUBMISSION
====================================================================
1. AI201_LLM_XRay_Simple.pdf     — 9-slide presentation shown in class
2. AI201_Project_Summary.pdf     — One-page project summary
3. README_Blackboard.txt         — This quick-start guide

(The full 13-slide technical deck is also available on GitHub under
 submission/AI201_Tiny_LLM_History_Slides.pdf.)

====================================================================
HOW TO RUN & PLAY WITH THE MODELS ON YOUR OWN COMPUTER
====================================================================
All code and the custom tokenizer are in the public GitHub repository.
The trained model weights (~104 MB each) download automatically on
first run from GitHub Releases.

Step 1 — Clone the repository:
    git clone https://github.com/quesentia/tiny-llm-history.git
    cd tiny-llm-history

Step 2 — Launch the Interactive Model X-Ray Debugger (opens in browser):
    uv run python xray/server.py --open

    Inside the browser UI you can switch between:
      - "Ultra-Tiny Glass Box" (2 layers, d=8 — every number visible)
      - "Real Trained Model"   (14.29M active params, 8 layers, d=384)
    Type any prompt, step layer-by-layer with exact tensor shapes, and
    click "+ Append Winner" to watch autoregressive generation live.

Step 3 — Try the Live Tool-Using Micro-Agent in the terminal:
    # Run the 4-question showcase demo:
    uv run python sft_agent/agent_cli.py --demo --device cpu

    # Or chat interactively (type your own math / encyclopedia questions):
    uv run python sft_agent/agent_cli.py --device cpu

Prerequisite: `uv` (https://docs.astral.sh/uv/) — it automatically
sets up Python 3.12 and PyTorch on macOS, Linux, or Windows.
