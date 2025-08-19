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


class LoggingMcpWorkbench(McpWorkbench):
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
        
        # Handle empty or missing predicted_answer
        if not predicted_answer or predicted_answer.strip() == "":
            return {
                "error": "No predicted answer provided. Please provide the answer you want to verify in the 'predicted_answer' parameter.",
                "is_correct": False,
                "usage_count": "error_empty_input",
                "example": "Call like: verify_answer(predicted_answer='200')"
            }
        
        self.verification_used = True
        is_correct = scalar_are_results_same(predicted_answer, self.ground_truth, 1e-2)
        
        result = {
            "is_correct": is_correct,
            "predicted_answer": predicted_answer,
            "feedback": "Correct! You can submit this answer." if is_correct else "Incorrect. Please recalculate and try a different approach.",
            "usage_count": "used"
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
                
                # Create a ToolResult-like object matching the calculator tool format
                class VerificationResult:
                    def __init__(self, verification_result):
                        self.type = "ToolResult"
                        self.name = "verify_answer"
                        self.is_error = verification_result.get("error") is not None
                        
                        # Format the result content similar to calculator tool
                        if verification_result.get("error"):
                            self.content = verification_result.get("error")
                        else:
                            is_correct = verification_result.get("is_correct", False)
                            feedback = verification_result.get("feedback", "")
                            self.content = f"Verification complete: {feedback}"
                        
                        self.result = [f"type='TextResultContent' content='{self.content}'"]
                    
                    def to_text(self):
                        """Required method for AutoGen framework compatibility"""
                        return self.content
                    
                    def __str__(self):
                        return self.content
                
                verification_result_obj = VerificationResult(result)
                
                # Log the tool result in the same format as calculator
                result_dict = {
                    "type": verification_result_obj.type,
                    "name": verification_result_obj.name,
                    "result": verification_result_obj.result,
                    "is_error": verification_result_obj.is_error
                }
                self.logger.info(f"✅ TOOL RESULT: {json.dumps(result_dict, indent=2)}")
                
                return verification_result_obj
                
            except Exception as e:
                self.logger.error(f"❌ VERIFICATION ERROR: {e}")
                # Return error in same format as calculator tool
                class VerificationErrorResult:
                    def __init__(self, error_msg):
                        self.type = "ToolResult"
                        self.name = "verify_answer"
                        self.content = f"Error: {error_msg}"
                        self.result = [f"type='TextResultContent' content='{self.content}'"]
                        self.is_error = True
                    
                    def to_text(self):
                        """Required method for AutoGen framework compatibility"""
                        return self.content
                    
                    def __str__(self):
                        return self.content
                
                error_result = VerificationErrorResult(str(e))
                error_dict = {
                    "type": error_result.type,
                    "name": error_result.name,
                    "result": error_result.result,
                    "is_error": error_result.is_error
                }
                self.logger.info(f"✅ TOOL RESULT: {json.dumps(error_dict, indent=2)}")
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
            "description": "Verify if your calculated answer is correct. Can only be used once per question. Use this to check your work before providing the final answer.",
            "parameters": {
                "type": "object",
                "properties": {
                    "predicted_answer": {
                        "title": "Predicted Answer",
                        "type": "string",
                        "description": "The numerical answer you calculated that you want to verify (e.g., '200', '3.14159', 'A')"
                    }
                },
                "required": ["predicted_answer"],
                "additionalProperties": False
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
    )
    return calc_agent


class CalcAgent(LitAgent):

    async def training_rollout_async(self, task: Any, rollout_id: str, resources: NamedResources) -> Any:
        llm: LLM = resources.get("main_llm")
        print(f"Starting MCP workbench for task: {task.get('question', 'Unknown')}")
        async with LoggingMcpWorkbench(calculator_mcp_server) as workbench:
        # async with McpWorkbench(calculator_mcp_server) as workbench:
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
                    "You have access to calculation tools and a verification tool. "
                    "Use the calculation tools to solve the problem step by step. "
                    "When you have calculated the answer, you MUST use the 'verify_answer' tool to check if it's correct. "
                    "After receiving verification results, immediately provide your final answer surrounded by three sharps (`###`), "
                    "in the form of ### ANSWER: <answer> ###. "
                )
                prompt = task["question"] + " " + output_format
                print(f"Sending prompt to agent: {prompt}")
                
                # Add timeout to prevent hanging
                import asyncio
                try:
                    result = await asyncio.wait_for(calc_agent.run(task=prompt), timeout=30.0)
                    print(f"Agent result: {result.messages[-1].content}")
                except asyncio.TimeoutError:
                    print("Agent timed out after 30 seconds")
                    answer = "None"
                    reward = await eval(answer, str(task["result"]))
                    print("answer: {} ground_truth: {} reward: {} (timeout)".format(answer, task["result"], reward))
                    print(f"Verification tool used: {workbench.verification_used}")
                    return
                
                # evaluate
                answer = re.search(r"###\s*ANSWER:\s*(.+?)(\s*###|$)", result.messages[-1].content)
                if answer:
                    answer = answer.group(1).strip()
                else:
                    # If no ### format found, extract from last message
                    answer = result.messages[-1].content.strip()
                    print(f"No ### format found, using full message: {answer}")
            except Exception as e:
                print("Failure:", str(e))
                answer = "None"
            reward = await eval(answer, str(task["result"]))  # reward is tracked with the decorator
            print("answer: {} ground_truth: {} reward: {}".format(answer, task["result"], reward))
            print(f"Verification tool used: {workbench.verification_used}")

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
    Trainer(n_workers=1, max_tasks=2).fit(CalcAgent(), "http://localhost:9999/")
