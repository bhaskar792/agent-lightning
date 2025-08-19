import math
import os
import string
import re
import logging
import json
import sys
from typing import Any

import sympy
from autogen_agentchat.agents import AssistantAgent
from autogen_core.models import ModelFamily
from autogen_ext.models.openai import OpenAIChatCompletionClient
from autogen_ext.tools.mcp import McpWorkbench, StdioServerParams

# import logging

# from autogen_core import EVENT_LOGGER_NAME

# logging.basicConfig(level=logging.WARNING)
# logger = logging.getLogger(EVENT_LOGGER_NAME)
# logger.addHandler(logging.StreamHandler())
# logger.setLevel(logging.INFO)


import logging

from autogen_agentchat import EVENT_LOGGER_NAME, TRACE_LOGGER_NAME

logging.basicConfig(level=logging.WARNING)

# For trace logging.
trace_logger = logging.getLogger(TRACE_LOGGER_NAME)
trace_logger.addHandler(logging.StreamHandler())
trace_logger.setLevel(logging.DEBUG)

# For structured message logging, such as low-level messages between agents.
event_logger = logging.getLogger(EVENT_LOGGER_NAME)
event_logger.addHandler(logging.StreamHandler())
event_logger.setLevel(logging.DEBUG)

from agentlightning import Trainer, LitAgent, NamedResources, LLM, reward, configure_logger, DevTaskLoader

configure_logger()

# Set up detailed logging for MCP communication
mcp_logger = logging.getLogger("autogen_ext.tools.mcp")
mcp_logger.setLevel(logging.DEBUG)
handler = logging.StreamHandler()
handler.setFormatter(logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s'))
mcp_logger.addHandler(handler)

# Also enable debug logging for JSON-RPC and subprocess communication
logging.getLogger("asyncio").setLevel(logging.DEBUG)
logging.getLogger().setLevel(logging.DEBUG)

calculator_mcp_server = StdioServerParams(command="uvx", args=["mcp-server-calculator"])


class LoggingMcpWorkbenchWithVerification(McpWorkbench):
    """Custom MCP workbench that logs all JSON-RPC messages and provides verification tool"""
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.logger = logging.getLogger("MCP_COMMUNICATION")
        self.logger.setLevel(logging.INFO)
        if not self.logger.handlers:
            handler = logging.StreamHandler()
            handler.setFormatter(logging.Formatter('%(asctime)s - MCP - %(message)s'))
            self.logger.addHandler(handler)
        
        # Store the ground truth for verification
        self.ground_truth = None
        self.verification_used = False
    
    def set_ground_truth(self, ground_truth: str):
        """Set the ground truth answer for verification"""
        self.ground_truth = str(ground_truth)
        self.verification_used = False
        self.logger.info(f"🎯 Ground truth set for verification: {self.ground_truth}")
    
    async def verify_answer(self, predicted_answer: str) -> dict:
        """Tool function to verify if the predicted answer is correct"""
        if self.verification_used:
            return {
                "error": "Verification tool can only be used once per question",
                "is_correct": False,
                "usage_count": "exceeded"
            }
        
        if self.ground_truth is None:
            return {
                "error": "No ground truth available for verification",
                "is_correct": False,
                "usage_count": "error"
            }
        
        self.verification_used = True
        is_correct = scalar_are_results_same(predicted_answer, self.ground_truth, 1e-2)
        
        result = {
            "is_correct": is_correct,
            "predicted_answer": predicted_answer,
            "feedback": "Correct! You can submit this answer." if is_correct else "Incorrect. Please recalculate and try a different approach.",
            "usage_count": "used",
            "hint": "Double-check your calculations" if not is_correct else "Great work!"
        }
        
        self.logger.info(f"🔍 VERIFICATION: '{predicted_answer}' vs ground truth '{self.ground_truth}' -> {'✅ CORRECT' if is_correct else '❌ INCORRECT'}")
        return result
    
    async def call_tool(self, name: str, arguments: dict, **kwargs):
        """Override tool calls to handle custom verification tool and log them"""
        self.logger.info(f"🔧 TOOL CALL: {name} with arguments: {json.dumps(arguments, indent=2)}")
        
        # Handle our custom verification tool
        if name == "verify_answer":
            try:
                predicted_answer = arguments.get("predicted_answer", "")
                result = await self.verify_answer(predicted_answer)
                self.logger.info(f"✅ VERIFICATION RESULT: {json.dumps(result, indent=2)}")
                
                # Create a mock ToolResult-like object to match expected interface
                class VerificationResult:
                    def __init__(self, content):
                        self.content = content
                        self.is_error = False
                
                return VerificationResult(json.dumps(result, indent=2))
            except Exception as e:
                self.logger.error(f"❌ VERIFICATION ERROR: {e}")
                error_result = VerificationResult(json.dumps({
                    "error": f"Verification failed: {str(e)}",
                    "is_correct": False
                }))
                return error_result
        
        # Handle regular MCP tools
        try:
            result = await super().call_tool(name, arguments, **kwargs)
            # Handle ToolResult objects that aren't JSON serializable
            if hasattr(result, 'content'):
                result_content = result.content
            elif hasattr(result, '__dict__'):
                result_content = {k: v for k, v in result.__dict__.items() if not k.startswith('_')}
            else:
                result_content = str(result)
            self.logger.info(f"✅ TOOL RESULT: {json.dumps(result_content, indent=2, default=str)}")
            return result
        except Exception as e:
            self.logger.error(f"❌ TOOL ERROR: {e}")
            raise
    
    async def list_tools(self):
        """Override to add our custom verification tool and log available tools"""
        # Get the original MCP tools
        mcp_tools = await super().list_tools()
        
        # Add our custom verification tool
        verification_tool = {
            "name": "verify_answer",
            "description": "Verify if your calculated answer is correct against the expected result. IMPORTANT: Can only be used once per question/prompt. Use this to check your work before providing the final answer. This tool will tell you if your answer is correct or incorrect.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "predicted_answer": {
                        "type": "string",
                        "description": "The numerical answer you calculated that you want to verify (e.g., '42', '3.14159', 'A')"
                    }
                },
                "required": ["predicted_answer"]
            },
            "usage_constraints": {
                "max_calls_per_prompt": 1,
                "description": "This tool can only be called once per conversation/prompt to encourage careful calculation before verification"
            },
            "strict": True,
            "function_calling_rules": {
                "single_use": True,
                "enforce_limit": True,
                "limit_per_conversation": 1
            }
        }
        
        # Combine tools
        all_tools = list(mcp_tools) if mcp_tools else []
        all_tools.append(verification_tool)
        
        try:
            # Handle both dict and object formats for tools
            if all_tools and isinstance(all_tools[0], dict):
                tool_names = [tool.get('name', str(tool)) for tool in all_tools]
            else:
                tool_names = [getattr(tool, 'name', str(tool)) for tool in all_tools]
            self.logger.info(f"📋 AVAILABLE TOOLS: {tool_names}")
        except Exception as e:
            self.logger.info(f"📋 AVAILABLE TOOLS: {len(all_tools) if all_tools else 0} tools (error logging names: {e})")
        
        return all_tools


# Copied and adapted from https://github.com/prompteus/calc-x/blob/master/gadgets/metrics.py


def normalize_option(option: str) -> str:
    """
    >>> normalize_option("  (A)  \n")
    'A'
    """
    return re.sub(r"(\s+|\(|\))", "", option)


def is_option_result(result: str) -> bool:
    """
    >>> is_option_result("  A)  \n")
    True
    >>> is_option_result("  23/7 ")
    False
    """
    return normalize_option(result) in list(string.ascii_letters)


def float_eval(input_str: str) -> float:
    if " = around " in input_str:
        input_str = input_str.split(" = around ")[0]
    expr = sympy.parse_expr(input_str, evaluate=True)
    return float(expr.evalf())


def scalar_are_results_same(pred_result: str, true_result: str, rel_tol: float) -> bool:
    pred_result = str(pred_result) if pred_result is not None else ""
    true_result = str(true_result) if true_result is not None else ""

    if pred_result.strip() == true_result.strip():
        return True

    if is_option_result(true_result):
        # The task is to select correct option
        true_result = normalize_option(true_result)
        pred_result = normalize_option(pred_result)
        return pred_result == true_result

    # The task is to calculate the result as a number
    try:
        pred_float = float_eval(pred_result)
        true_float = float_eval(true_result)
        return math.isclose(pred_float, true_float, rel_tol=rel_tol)
    except Exception:
        pass

    return False


@reward
async def eval(prediction: str, ground_truth: str) -> float:
    return float(scalar_are_results_same(prediction, ground_truth, 1e-2))


def get_agent(model, openai_base_url, temperature, workbench):
    model_client = OpenAIChatCompletionClient(
        model=model,
        base_url=openai_base_url,
        api_key=os.environ.get("OPENAI_API_KEY", "token-abc123"),
        model_info={
            "vision": False,
            "function_calling": True,
            "json_output": False,
            "family": ModelFamily.UNKNOWN,
            "structured_output": False,
        },
        temperature=temperature,
    )

    calc_agent = AssistantAgent(
        name="calc",
        model_client=model_client,
        workbench=workbench,
        reflect_on_tool_use=True,
        system_message="""You are a helpful calculator assistant. You have access to calculation tools and a special verification tool.

WORKFLOW:
1. Read the math problem carefully
2. Use the calculation tools to solve the problem step by step
3. When you have calculated an answer, you can optionally use the 'verify_answer' tool to check if it's correct
4. The verification tool can only be used ONCE per question, so use it wisely
5. Provide your final answer in the required format

Remember: The verify_answer tool will tell you if your calculated answer is correct or not. Use it to double-check your work before submitting your final answer.""",
    )
    return calc_agent


class CalcAgentWithVerification(LitAgent):

    async def training_rollout_async(self, task: Any, rollout_id: str, resources: NamedResources) -> Any:
        llm: LLM = resources.get("main_llm")
        print(f"Starting MCP workbench for task: {task.get('question', 'Unknown')}")
        async with LoggingMcpWorkbenchWithVerification(calculator_mcp_server) as workbench:
            print("MCP workbench connected successfully")
            
            # Set the ground truth for verification tool
            workbench.set_ground_truth(str(task["result"]))
            
            calc_agent = get_agent(
                llm.model,
                llm.endpoint,
                llm.sampling_parameters.get("temperature", 0.7),
                workbench,
            )
            try:
                output_format = (
                    "\n\nINSTRUCTIONS:\n"
                    "• You have access to calculation tools and a verification tool\n"
                    "• Use the calculation tools to solve the problem step by step\n" 
                    "• When you think you have the answer, you can use the 'verify_answer' tool to check if it's correct\n"
                    "• The verification tool can only be used ONCE, so make sure you're confident in your calculation first\n"
                    "• After solving (and optionally verifying), provide your final answer surrounded by three sharps (###)\n"
                    "• Format: ### ANSWER: <your_answer> ###\n"
                    "\nProblem to solve:"
                )
                prompt = task["question"] + output_format
                print(f"Sending prompt to agent: {prompt}")
                result = await calc_agent.run(task=prompt)
                print(f"Agent result: {result.messages[-1].content}")
                
                # evaluate
                answer = re.search(r"###\s*ANSWER:\s*(.+?)(\s*###|$)", result.messages[-1].content)
                if answer:
                    answer = answer.group(1).strip()
                else:
                    answer = result.messages[-1].content
            except Exception as e:
                print("Failure:", str(e))
                answer = "None"
            
            reward = await eval(answer, str(task["result"]))  # reward is tracked with the decorator
            print("="*50)
            print(f"RESULT SUMMARY:")
            print(f"Answer: {answer}")
            print(f"Ground Truth: {task['result']}")
            print(f"Reward: {reward}")
            print(f"Verification Tool Used: {workbench.verification_used}")
            print("="*50)

    async def validation_rollout_async(self, task: Any, rollout_id: str, resources: NamedResources) -> Any:
        llm: LLM = resources.get("main_llm")
        resources = {
            "main_llm": LLM(
                endpoint=llm.endpoint,
                model=llm.model,
                sampling_parameters={"temperature": 0},
            )
        }
        return await self.training_rollout_async(task, rollout_id, resources)


if __name__ == "__main__":
    Trainer(n_workers=1, max_tasks=2).fit(CalcAgentWithVerification(), "http://localhost:9999/")
