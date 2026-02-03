# =========================================================
# 🔥 Chain-of-Thought Groq Agent (FIXED VERSION)
# Fixed response parsing and JSON handling
# =========================================================

import os
import json
import time
import logging
import requests
import ast
import operator as op
from pathlib import Path
from dotenv import load_dotenv
from groq import Groq
from dataclasses import dataclass
from typing import Optional, Dict, Any


# =========================
# Configuration & Logging
# =========================
@dataclass
class Config:
    """Configuration for the agent"""
    max_iterations: int = 10
    tool_timeout: float = 5.0
    retry_attempts: int = 4
    backoff_base: int = 2
    weather_timeout: float = 0.6
    max_input_length: int = 2000
    model: str = "llama-3.1-8b-instant"
    temperature: float = 0.3


logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# =========================
# Load API key
# =========================
def load_api_key() -> str:
    """Load API key from environment"""
    env_paths = [
        Path.cwd() / ".env",
        Path.home() / ".env",
        Path(__file__).parent / ".env"
    ]
    
    for env_path in env_paths:
        if env_path.exists():
            load_dotenv(dotenv_path=env_path)
            logger.info(f"✅ Loaded .env from {env_path}")
            break
    else:
        logger.warning("⚠️ No .env file found, relying on environment variables")
    
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY not found in environment")
    
    return api_key


try:
    api_key = load_api_key()
    client = Groq(api_key=api_key)
    logger.info("✅ Groq client initialized")
except ValueError as e:
    logger.error(f"❌ Failed to initialize Groq client: {e}")
    raise


# =========================
# Weather function
# =========================
def get_weather(city: str) -> str:
    """Fetch weather for a city"""
    if not city or len(city.strip()) == 0:
        return "Error: City name is required"
    
    city = city.strip()[:50]
    url = f"https://wttr.in/{city.replace(' ', '+')}?format=%C+%t"
    
    try:
        response = requests.get(url, timeout=Config.weather_timeout)
        if response.status_code == 200:
            weather_info = response.text.strip()
            logger.info(f"📍 Weather fetched for {city}: {weather_info}")
            return f"The weather in {city} is {weather_info}"
        else:
            return f"Error: Could not fetch weather for {city} (HTTP {response.status_code})"
    
    except requests.exceptions.Timeout:
        return f"Error: Weather service timeout for {city}"
    except requests.exceptions.ConnectionError:
        return f"Error: Connection failed for {city}"
    except requests.exceptions.RequestException as e:
        logger.warning(f"Weather API error: {e}")
        return f"Error: Weather service unavailable"
    except Exception as e:
        logger.error(f"Unexpected error in get_weather: {e}")
        return "Error: Unexpected weather service error"


# =========================
# Safe calculator
# =========================
operators = {
    ast.Add: op.add,
    ast.Sub: op.sub,
    ast.Mult: op.mul,
    ast.Div: op.truediv,
}


def safe_calculate(expr: str) -> str:
    """Safely evaluate math expressions"""
    if not expr or len(expr.strip()) == 0:
        return "Error: Expression is required"
    
    expr = expr.strip()[:200]
    
    def evaluate(node):
        if isinstance(node, ast.Num):
            return node.n
        elif isinstance(node, ast.BinOp):
            left = evaluate(node.left)
            right = evaluate(node.right)
            return operators[type(node.op)](left, right)
        else:
            raise TypeError(f"Unsupported node type: {type(node)}")
    
    try:
        node = ast.parse(expr, mode="eval").body
        result = evaluate(node)
        
        if isinstance(result, float) and result != result:
            return "Error: Invalid result"
        
        logger.info(f"📊 Calculation: {expr} = {result}")
        return str(result)
    
    except ZeroDivisionError:
        return "Error: Division by zero"
    except TypeError:
        return "Error: Invalid expression"
    except SyntaxError:
        return "Error: Invalid syntax"
    except Exception as e:
        logger.error(f"Calculator error: {e}")
        return "Error: Could not evaluate"


# =========================
# Tool executor
# =========================
def execute_tool(tool_name: str, tool_input: str) -> Dict[str, Any]:
    """Execute a tool"""
    tool_input = tool_input.strip() if tool_input else ""
    
    if not tool_name:
        return {"success": False, "error": "Tool name is required"}
    
    tool_name = tool_name.lower()
    
    if tool_name == "get_weather":
        if not tool_input:
            return {"success": False, "error": "City name is required"}
        result = get_weather(tool_input)
        return {
            "success": "Error" not in result,
            "tool": tool_name,
            "result": result
        }
    
    elif tool_name == "safe_calculate":
        if not tool_input:
            return {"success": False, "error": "Expression is required"}
        result = safe_calculate(tool_input)
        return {
            "success": "Error" not in result,
            "tool": tool_name,
            "result": result
        }
    
    else:
        return {
            "success": False,
            "error": f"Unknown tool: {tool_name}"
        }


# =========================
# IMPROVED System Prompt
# =========================
SYSTEM_PROMPT = """You are an AI assistant that helps with weather information and calculations.

When a user asks something:
1. If it's about weather: Use the get_weather tool
2. If it's about math: Use the safe_calculate tool
3. Otherwise: Answer directly

Always respond with EXACTLY ONE line of output in this format:
{"step":"OUTPUT","content":"Your response here"}

DO NOT output multiple JSON objects. Output only ONE JSON line.

Available tools:
- get_weather(city): Get weather for a city
- safe_calculate(expression): Calculate math expressions

Examples:
- User asks "weather in London" → {"step":"OUTPUT","content":"I'll get weather for London","tool":"get_weather","input":"London"}
- User asks "2+3" → {"step":"OUTPUT","content":"2+3=5","tool":"safe_calculate","input":"2+3"}
- User asks "hello" → {"step":"OUTPUT","content":"Hello! How can I help?"}
"""


# =========================
# Run step function
# =========================
def run_step(history: list, config: Config, retries: Optional[int] = None) -> str:
    """Call Groq API"""
    if retries is None:
        retries = config.retry_attempts
    
    for attempt in range(retries):
        try:
            response = client.chat.completions.create(
                model=config.model,
                messages=history,
                temperature=config.temperature
            )
            return response.choices[0].message.content.strip()
        
        except Exception as e:
            error_str = str(e)
            
            if "429" in error_str:
                wait_time = config.backoff_base ** attempt
                logger.warning(f"⚠️ Rate limit - Retrying in {wait_time}s")
                time.sleep(wait_time)
            
            elif "500" in error_str or "503" in error_str:
                wait_time = config.backoff_base ** attempt
                logger.warning(f"⚠️ Server error - Retrying in {wait_time}s")
                time.sleep(wait_time)
            
            else:
                logger.error(f"❌ API error: {error_str}")
                raise
    
    logger.error(f"❌ Max retries exceeded")
    return '{"step":"OUTPUT","content":"Server busy. Please try again."}'


# =========================
# FIXED: Better response parsing
# =========================
def parse_response(reply: str) -> Optional[Dict]:
    """Parse JSON response from LLM"""
    logger.debug(f"Raw reply: {reply}")
    
    # Try to find JSON in the response
    lines = reply.split('\n')
    
    for line in lines:
        line = line.strip()
        if not line:
            continue
        
        # Try to parse as JSON
        try:
            data = json.loads(line)
            logger.debug(f"Parsed JSON: {data}")
            return data
        except json.JSONDecodeError:
            continue
    
    # If no JSON found, try to extract it
    logger.warning(f"⚠️ Could not find valid JSON in: {reply[:100]}")
    return None


# =========================
# Main chat loop (FIXED)
# =========================
def main():
    """Main chat loop"""
    config = Config()
    
    print("🚀 Groq Weather & Calculator Assistant")
    print("💬 Ask about weather or math calculations")
    print("📝 Type 'exit' to quit\n")
    
    while True:
        try:
            user_input = input("You > ").strip()
            
            if user_input.lower() == "exit":
                print("👋 Goodbye!")
                break
            
            if not user_input:
                print("⚠️ Please enter a query.")
                continue
            
            if len(user_input) > config.max_input_length:
                print(f"⚠️ Query too long. Max {config.max_input_length} chars.")
                continue
            
            logger.info(f"📝 User query: {user_input}")
            
            # Initialize history
            history = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_input}
            ]
            
            # Get response
            print("\n⏳ Processing...\n")
            reply = run_step(history, config)
            time.sleep(0.3)
            
            # Parse response
            data = parse_response(reply)
            
            if data is None:
                print(f"❌ Error: Could not parse response\n")
                logger.error(f"Failed to parse: {reply}")
                continue
            
            step = data.get("step", "").upper()
            content = data.get("content", "No response")
            tool = data.get("tool")
            tool_input = data.get("input")
            
            # Handle TOOL step
            if tool and tool_input:
                print(f"🔧 Calling tool: {tool}({tool_input})")
                result = execute_tool(tool, tool_input)
                tool_result = result.get("result", result.get("error", "Unknown"))
                print(f"📊 Result: {tool_result}\n")
                
                # Print final content
                print(f"📝 Answer: {content}\n")
            else:
                # Just output the content
                print(f"📝 Answer: {content}\n")
            
        except KeyboardInterrupt:
            print("\n\n👋 Interrupted. Goodbye!")
            break
        except Exception as e:
            logger.error(f"❌ Error: {e}", exc_info=True)
            print(f"❌ Error: {str(e)}\n")


# =========================
# Entry point
# =========================
if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logger.critical(f"❌ Fatal error: {e}", exc_info=True)
        raise
