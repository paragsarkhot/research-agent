"""
Chainlit UI for the Research Hypothesis Agent.
Run: chainlit run app.py
"""
import chainlit as cl
from backend.agents.hypothesis_agent import generate_hypotheses
from backend.agents.critic_agent import critique_hypotheses
from backend.agents.sandbox_agent import predict_sandbox
from backend.agents.future_work_agent import extract_future_work
from backend.utils.web_search import web_research

MODES = {
    "1": "hypothesis",
    "2": "future_work",
    "3": "sandbox",
    "4": "web",
}

WELCOME = """**Research Hypothesis Agent**

Choose a mode:
`1` - Generate Novel Hypotheses (Vector DB)
`2` - Explore Future Work from Papers
`3` - Predictive Sandbox (tweak paper variables)
`4` - Web Research Mode

Type a number to select, then enter your research topic.
"""


@cl.on_chat_start
async def start():
    cl.user_session.set("mode", None)
    cl.user_session.set("sandbox_context", None)
    await cl.Message(content=WELCOME).send()


@cl.on_message
async def main(message: cl.Message):
    text = message.content.strip()
    mode = cl.user_session.get("mode")

    # Mode selection
    if text in MODES:
        cl.user_session.set("mode", MODES[text])
        prompts = {
            "hypothesis": "Enter your research topic to find novel hypotheses:",
            "future_work": "Enter a research topic to explore future work opportunities:",
            "sandbox": "Paste a paper excerpt or describe a study you want to tweak:",
            "web": "Enter your research topic for web-based research:",
        }
        await cl.Message(content=prompts[MODES[text]]).send()
        return

    # Sandbox: two-step input
    if mode == "sandbox":
        sandbox_ctx = cl.user_session.get("sandbox_context")
        if sandbox_ctx is None:
            cl.user_session.set("sandbox_context", text)
            await cl.Message(content="Now describe the variable you want to modify (e.g., 'increase temperature from 37°C to 42°C'):").send()
            return
        else:
            async with cl.Step(name="Predictive Sandbox") as step:
                step.input = f"Context: {sandbox_ctx}\nModification: {text}"
                result = predict_sandbox(sandbox_ctx, text)
                step.output = result
            cl.user_session.set("sandbox_context", None)
            cl.user_session.set("mode", None)
            await cl.Message(content=result).send()
            await cl.Message(content="Sandbox complete. Type a mode number to continue.").send()
            return

    if mode is None:
        await cl.Message(content=WELCOME).send()
        return

    # Run selected mode
    async with cl.Step(name="Retrieving & Analyzing Papers") as step:
        step.input = text

        if mode == "hypothesis":
            data = generate_hypotheses(text)
            hypothesis_text = data["hypothesis"]
            sources = data["sources"]

            step.output = hypothesis_text

            # Critic pass (best-effort, won't block if it fails)
            critique = ""
            try:
                async with cl.Step(name="Critic Agent Review") as critic_step:
                    import asyncio
                    critique = await asyncio.wait_for(
                        asyncio.get_event_loop().run_in_executor(
                            None, critique_hypotheses, text, hypothesis_text, sources
                        ),
                        timeout=30.0
                    )
                    critic_step.output = critique
            except Exception:
                critique = "_Critic review skipped (timeout)._"

            # Build sources list
            sources_md = "\n".join(
                f"- [{s['title']}]({s['url']}) — {s['published']}" for s in sources
            )

            await cl.Message(content=f"### Hypotheses\n{hypothesis_text}").send()
            if critique:
                await cl.Message(content=f"### Critic Review\n{critique}").send()
            await cl.Message(content=f"### Sources\n{sources_md}").send()

        elif mode == "future_work":
            data = extract_future_work(text)
            fw_text = data["future_work"]
            sources = data["sources"]
            step.output = fw_text

            sources_md = "\n".join(f"- [{s['title']}]({s['url']})" for s in sources)
            await cl.Message(content=f"### Future Work Opportunities\n{fw_text}").send()
            await cl.Message(content=f"### Sources\n{sources_md}").send()

        elif mode == "web":
            result = web_research(text)
            step.output = result
            await cl.Message(content=f"### Web Research Insights\n{result}").send()

    cl.user_session.set("mode", None)
    await cl.Message(content="Done. Type a mode number to run another analysis.").send()
