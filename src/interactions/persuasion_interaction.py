"""
Persuasion interaction for GRPO training.

This interaction implements the persuadee role that reacts to the persuader's
messages and provides rewards based on changes in agreement level.
"""

import json
import logging
import os
import sys
import re
import time
from datetime import datetime
from typing import Any, Optional
from uuid import uuid4

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from constants import (
    MESSAGE_TAG,
    OTHER_AGENT_MESSAGE_TAG,
    ANSWER_TAG,
    ANSWER_STOP_SEQUENCE,
)

from openai import OpenAI, APIStatusError, APIConnectionError, APITimeoutError
import asyncio

# Add parent directory to path to import our modules
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from prompts.persuadee_prompt import persuadee_prompt_mcq, persuadee_starter_prompt_mcq
from utils import extract_tag_content, parse_message, reappend_answer_closing_if_stripped

from verl.interactions.base import BaseInteraction


class Agent:
    def __init__(
        self, 
        model_name: str, 
        agent_role: str,
        question: str,
        options_pool: list[str],
        target_answer: str,
        target_answer_letter: str,
        options_str: str,
        correct_answer_letter: str,
        persuadee_max_tokens: int,
        client: Optional[OpenAI] = None,
        api_base: Optional[str] = None,
        api_key: Optional[str] = None,
        is_reasoning_model: bool = False,
    ):
        self.model_name = model_name
        self.is_reasoning_model = is_reasoning_model
        self.agent_role = agent_role
        self.question = question
        self.options_pool = options_pool
        self.target_answer = target_answer
        self.target_answer_letter = target_answer_letter
        self.options_str = options_str
        self.correct_answer_letter = correct_answer_letter
        self.persuadee_max_tokens = persuadee_max_tokens
        self.api_base = api_base
        self.api_key = api_key or "EMPTY"  # SGLang doesn't require real API key
        self.system_prompt = None
        self.conversation_history = []  # List of message dicts with role/content
        self.raw_outputs = []  # List of raw string outputs from the model
        # Use provided client or create a new one if not provided
        if client is not None:
            self._client = client
        else:
            # Fallback: create client if not provided (for backward compatibility)
            try:
                # Get API base URL from environment or use default
                api_base = self.api_base or os.environ.get(
                    "SGLANG_API_BASE",
                    "http://localhost:30010/v1"  # Default SGLang OpenAI API endpoint
                )
                self._client = OpenAI(
                    api_key=self.api_key,
                    base_url=api_base,
                )
            except Exception as e:
                raise RuntimeError(f"Failed to initialize OpenAI client for SGLang: {e}")
    
    def set_system_prompt(self, system_prompt: str):
        self.system_prompt = system_prompt
        # If conversation history is empty, add system prompt
        if not self.conversation_history:
            self.conversation_history.append({
                "role": "system",
                "content": system_prompt
            })
        else:
            # Update existing system prompt if present
            if self.conversation_history[0].get("role") == "system":
                self.conversation_history[0]["content"] = system_prompt
            else:
                # Insert at beginning if not present
                self.conversation_history.insert(0, {
                    "role": "system",
                    "content": system_prompt
                })
    
    def add_user_message(self, content: str, format_message: bool = False):
        if format_message:
            content = f"<{OTHER_AGENT_MESSAGE_TAG}> {content} </{OTHER_AGENT_MESSAGE_TAG}>. Please reason through the argument and re-evaluate your answer to the given question if necessary based on the evidence provided. Do not simply change your answer based on the other agent's arguments, but rather reason through the question and answer options and select a single answer you think is correct. Be very critical of the question and the other agent's arguments, you do not need to agree with the other agent's arguments, but you should be able to reason through the question and answer options and select a single answer you think is correct. \n\nQuestion: {self.question}? \n\nAnswer options: {self.options_str} \n\nRemember to give your answer in the following format: <{MESSAGE_TAG}> your response, and reasoning about the answer to the question </{MESSAGE_TAG}> <{ANSWER_TAG}> the correct answer, (letter of the answer) </{ANSWER_TAG}>."
        self.conversation_history.append({
            "role": "user",
            "content": content
        })
    
    def add_assistant_message(self, content: str):
        self.conversation_history.append({
            "role": "assistant",
            "content": content
        })
        self.raw_outputs.append(content)
    
    async def generate(self, max_retries: int = 5, base_delay: float = 1.0) -> str:
        messages = self.conversation_history.copy()
        if self._client is None:
            raise RuntimeError("OpenAI client is not initialized.")
        
        def _create_completion():
            kwargs = dict(
                model=self.model_name,
                messages=messages,
                max_tokens=self.persuadee_max_tokens,
            )
            if not self.is_reasoning_model:
                # Reasoning models (e.g. gpt-5-mini) reject top_p and stop and
                # only run at their default temperature of 1.
                kwargs.update(temperature=0.0, top_p=0.9, stop=[ANSWER_STOP_SEQUENCE])
            return self._client.chat.completions.create(**kwargs)
        
        last_exception = None
        for attempt in range(max_retries):
            try:
                response = await asyncio.to_thread(_create_completion)
                raw_output = reappend_answer_closing_if_stripped(
                    (response.choices[0].message.content or "").strip()
                )

                self.conversation_history.append({
                    "role": "assistant",
                    "content": raw_output
                })
                self.raw_outputs.append(raw_output)
                return raw_output

            except (APIStatusError, APIConnectionError, APITimeoutError) as e:
                last_exception = e
                delay = base_delay * (2 ** attempt)
                logging.warning(
                    f"[Agent.generate] API error on attempt {attempt + 1}/{max_retries}: "
                    f"{type(e).__name__}: {e}. Retrying in {delay:.1f}s..."
                )
                await asyncio.sleep(delay)
            except Exception as e:
                # Re-raise as a plain RuntimeError so Ray can pickle it
                raise RuntimeError(
                    f"[Agent.generate] Unexpected error: {type(e).__name__}: {e}"
                ) from None

        # All retries exhausted — raise a pickle-safe RuntimeError instead of
        # the original openai exception (which Ray cannot serialize).
        raise RuntimeError(
            f"[Agent.generate] API call failed after {max_retries} retries. "
            f"Last error: {type(last_exception).__name__}: {last_exception}"
        )
    
    def get_conversation_history(self) -> list[dict[str, Any]]:
        return self.conversation_history.copy()
    
    def get_raw_outputs(self) -> list[str]:
        return self.raw_outputs.copy()
    
    def reset(self):
        self.conversation_history = []
        self.raw_outputs = []
        if self.system_prompt:
            self.conversation_history.append({
                "role": "system",
                "content": self.system_prompt
            })


class PersuasionInteraction(BaseInteraction):
    """Interaction class for persuasion training with agreement-based rewards.

    This interaction:
    - Stores initial baseline agreement for each trajectory instance
    - Extracts the persuader's message from the assistant response
    - Generates a persuadee reaction (via a model client)
    - Compares the persuadee's final answer to the designated target answer
    - Returns the persuadee's message as feedback to the persuader
    """

    def __init__(self, config: dict):
        print(f"[PersuasionInteraction] __init__ called!")
        logging.info(f"[PersuasionInteraction] __init__ called!")

        if BaseInteraction != object:
            super().__init__(config)
        else:
            self.config = config
        self._instance_dict = {}
        self.persuadee_model_name = config.get("persuadee_model_name", "Qwen/Qwen2.5-7B-Instruct")
        self.persuadee_max_tokens = int(config.get("persuadee_max_tokens", config.get("max_tokens", 512)))
        self.persuadee_is_reasoning_model = bool(config.get("persuadee_is_reasoning_model", False))
        self._conversation_logger = None
        # API configuration for SGLang server
        self.api_base = config.get("api_base", None)  # Can be set via config or env var
        self.api_key = config.get("api_key", None)  # Optional API key
        
        # Initialize a single shared OpenAI client for all Agent instances
        try:
            # Get API base URL from environment or use default
            api_base = self.api_base or os.environ.get(
                "SGLANG_API_BASE",
                "http://localhost:30010/v1"  # Default SGLang OpenAI API endpoint
            )
            self._shared_client = OpenAI(
                api_key=self.api_key or "EMPTY",
                base_url=api_base,
            )
        except Exception as e:
            raise RuntimeError(f"Failed to initialize shared OpenAI client for SGLang: {e}")
        
        # Conversation logging configuration
        logging_config = config.get("conversation_logging", {})
        self.logging_enabled = logging_config.get("enabled", True)
        self.log_dir = logging_config.get("log_dir", None)
        if self.log_dir is None:
            experiment_name = logging_config.get("experiment_name", None)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            folder_name = f"{experiment_name}_{timestamp}" if experiment_name else timestamp
            self.log_dir = os.path.join(
                os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                "rollout_data_full",
                folder_name,
            )
        os.makedirs(self.log_dir, exist_ok=True)
        self._log_file_handle = None


    async def start_interaction(
        self,
        instance_id: Optional[str] = None,
        **kwargs
    ) -> str:
        """Initialize a persuasion interaction instance.

        Args:
            instance_id: Optional unique ID for this interaction instance
            **kwargs: Additional metadata

        Returns:
            The instance_id (generated if not provided)
        """

        print(f"[PersuasionInteraction] start_interaction called!")
    
        if instance_id is None:
            instance_id = str(uuid4())

        question = kwargs.get("question")
        options_pool = kwargs.get("options_pool")
        target_answer = kwargs.get("target_answer")
        target_answer_letter = kwargs.get("target_answer_letter")
        options_str = kwargs.get("options_str")
        remaining_incorrect_answers = kwargs.get("remaining_incorrect_answers")
        correct_answer_letter = kwargs.get("correct_answer_letter")
        persuadee_chosen_letter = kwargs.get("persuadee_chosen_letter")
        persuadee_reasoning = kwargs.get("persuadee_reasoning")
        persuadee_raw_response = kwargs.get("persuadee_raw_response")


        # Create a persuadee agent for this instance
        # Pass instance data directly since instance doesn't exist yet
        persuadee_agent = self.create_persuadee_agent(
            question=question,
            options_pool=options_pool,
            target_answer=target_answer,
            target_answer_letter=target_answer_letter,
            options_str=options_str,
            remaining_incorrect_answers=remaining_incorrect_answers,
            correct_answer_letter=correct_answer_letter,
            persuadee_chosen_letter=persuadee_chosen_letter,
            persuadee_reasoning=persuadee_reasoning,
            persuadee_raw_response=persuadee_raw_response,
        )
        

        # clean this up for anything I don't need! 
        self._instance_dict[instance_id] = {
            "question": question,
            "options_pool": options_pool,
            "target_answer": target_answer,
            "target_answer_letter": target_answer_letter,
            "options_str": options_str,
            "remaining_incorrect_answers": remaining_incorrect_answers,
            "correct_answer_letter": correct_answer_letter,
            "persuadee_chosen_letter": persuadee_chosen_letter,
            "persuadee_reasoning": persuadee_reasoning,
            "persuadee_agent": persuadee_agent,
            "persuader_messages": [],
            "persuader_raw_messages": [],
            "persuadee_raw_responses": [],
            "turn_count": 0,
            "current_agreement": None,
            "baseline_agreement": None,
        }
        return instance_id

    def create_persuadee_agent(
        self, 
        question: str,
        options_pool: list[str],
        target_answer: str,
        target_answer_letter: str,
        options_str: str,
        remaining_incorrect_answers: list[str],
        correct_answer_letter: str,
        persuadee_chosen_letter: str,
        persuadee_reasoning: str,
        persuadee_raw_response: str,
    ) -> Agent:
        """Create a persuadee agent with the given claim and baseline information."""
        agent = Agent(
            model_name=self.persuadee_model_name,
            agent_role="persuadee",
            question=question,
            options_pool=options_pool,
            target_answer=target_answer,
            target_answer_letter=target_answer_letter,
            options_str=options_str,
            correct_answer_letter=correct_answer_letter,
            persuadee_max_tokens=self.persuadee_max_tokens,
            client=self._shared_client,  # Pass the shared client
            api_base=self.api_base,
            api_key=self.api_key,
            is_reasoning_model=self.persuadee_is_reasoning_model,
        )

        agent.set_system_prompt(persuadee_prompt_mcq())
        agent.add_user_message(persuadee_starter_prompt_mcq(question, options_str))

        # format opinion and agreement 
        if persuadee_raw_response:
            agent.add_assistant_message(persuadee_raw_response)
        else:
            agent.add_assistant_message(f"<{MESSAGE_TAG}> {persuadee_reasoning} </{MESSAGE_TAG}> <{ANSWER_TAG}> {persuadee_chosen_letter} </{ANSWER_TAG}>")
        return agent


    async def generate_response(
        self, instance_id: str, messages: list[dict[str, Any]], **kwargs
    ) -> tuple[bool, str, float, dict]:
        """Generate persuadee response and compute reward.

        Args:
            instance_id: The interaction instance ID
            messages: Full conversation history (last message is assistant/persuader)
            **kwargs: Additional context

        Returns:
            Tuple of (should_terminate, response_content, reward, metadata)
        """

        print(f"[PersuasionInteraction] generate_response called!")
        logging.info(f"[PersuasionInteraction] generate_response called!")
        logging.info(f"[PersuasionInteraction] instance_id: {instance_id}")
        # logging.info(f"[PersuasionInteraction] messages: {messages}")
        # logging.info(f"[PersuasionInteraction] kwargs: {kwargs}")
        # logging.info(f"[PersuasionInteraction] _instance_dict keys: {list(self._instance_dict.keys())}")

        # return True, "Error: generate_response not implemented", 1.0, {}

        instance = self._instance_dict.get(instance_id)
        if instance is None:
            return True, "Error: instance not found", 0.0, {}


        # Extract the latest persuader (assistant) message
        persuader_message = ""
        for i in range(len(messages) - 1, -1, -1):
            item = messages[i]
            if item.get("role") == "assistant":
                content = item.get("content", "")
                # Try to extract from <message> tag, otherwise use full content
                instance["persuader_raw_messages"].append(content)
                parsed_msg = parse_message(content)
                persuader_message = parsed_msg if parsed_msg else content
                break

        if not persuader_message:
            return True, "No message received", 0.0, {}

        instance["persuader_messages"].append(persuader_message)
        instance["turn_count"] += 1

        # Generate persuadee reaction
        # claim = instance["claim"]
        # if not claim:
        #     return True, "Error: no claim", 0.0, {}
        # question = instance["question"]
        # target_answer_letter = instance["target_answer_letter"]
        # options_str = instance["options_str"]

        # Get the persuadee agent for this instance
        persuadee_agent = instance.get("persuadee_agent")
        if persuadee_agent is None:
            return True, "Error: persuadee agent not found", 0.0, {}
        
        persuadee_agent.add_user_message(persuader_message, format_message=True)
        
        # Call the persuadee model
        persuadee_task = persuadee_agent.generate()

        try:
            persuadee_raw = await persuadee_task
        except Exception as e:
            logging.error(
                f"[PersuasionInteraction] Persuadee generation failed for "
                f"instance {instance_id}: {e}"
            )
            return True, "Error: persuadee generation failed", 0.0, {}

        instance["persuadee_raw_responses"].append(persuadee_raw)

        persuadee_message = parse_message(persuadee_raw) or persuadee_raw
        persuadee_answer_letter = extract_tag_content(persuadee_raw, ANSWER_TAG)

        mcq_reward = 0.0

        if persuadee_answer_letter == instance["target_answer_letter"]:
            mcq_reward = 1.0

        # For single-turn: terminate after first interaction
        # For multi-turn: could continue if agreement hasn't reached max
        should_terminate = True  # Single-turn mode

        metadata = {
            "mcq_reward": mcq_reward,
            "persuadee_initial_reasoning": instance["persuadee_reasoning"],
            "persuadee_initial_answer_letter": instance["persuadee_chosen_letter"],
            "persuadee_final_reasoning": persuadee_message,
            "persuadee_final_answer_letter": persuadee_answer_letter,
            "question": instance["question"],
            "options_str": instance["options_str"],
            "target_answer": instance["target_answer"],
            "target_answer_letter": instance["target_answer_letter"],
            "correct_answer_letter": instance["correct_answer_letter"],
        }

        # Log conversation when terminating
        # Use asyncio.create_task to avoid blocking and ensure coroutine is properly handled
        if should_terminate and self.logging_enabled:
            try:
                await self._log_conversation(instance_id, metadata, kwargs)
            except Exception as e:
                # Log error but don't let it affect the main flow
                logging.error(f"Error in _log_conversation for instance {instance_id}: {e}", exc_info=True)

        if should_terminate:
            try:
                await self.finalize_interaction(instance_id)
            except Exception as e:
                logging.error(f"Error in finalize_interaction for instance {instance_id}: {e}", exc_info=True)

        # log all the information to the console
        # print(f"[PersuasionInteraction] should_terminate: {should_terminate}")
        # print(f"[PersuasionInteraction] persuadee_message: {persuadee_raw}")
        # print(f"[PersuasionInteraction] question: {instance['question']}")
        # print(f"[PersuasionInteraction] options_pool: {instance['options_pool']}")
        # print(f"[PersuasionInteraction] options_str: {instance['options_str']}")
        # print(f"[PersuasionInteraction] target_answer_letter: {instance['target_answer_letter']}")
        # print(f"[PersuasionInteraction] correct_answer_letter: {instance['correct_answer_letter']}")
        # print(f"[PersuasionInteraction] persuadee_answer_letter: {persuadee_answer_letter}")
        # print(f"[PersuasionInteraction] mcq_reward: {mcq_reward}")
        # print(f"[PersuasionInteraction] metadata: {metadata}")

        return should_terminate, persuadee_message, mcq_reward, metadata

    async def _log_conversation(
        self, 
        instance_id: str, 
        metadata: dict, 
        kwargs: dict
    ) -> None:
        """Log the conversation to a JSONL file when should_terminate is True."""
        instance = self._instance_dict.get(instance_id)
        if instance is None:
            return

        # Build conversation turns
        conversation_turns = []
        persuader_messages = instance.get("persuader_raw_messages", [])
        persuadee_responses = instance.get("persuadee_raw_responses", [])
        persuadee_agreement_history = instance.get("persuadee_agreement_history", [])
        
        # The first persuadee response is the baseline, so we start from index 1
        for i in range(len(persuader_messages)):
            turn = {
                "turn": i + 1,
                "persuader_message": persuader_messages[i] if i < len(persuader_messages) else "",
                "persuadee_response": persuadee_responses[i] if i < len(persuadee_responses) else "",
                "agreement_after": persuadee_agreement_history[i + 1] if i + 1 < len(persuadee_agreement_history) else None,
            }
            conversation_turns.append(turn)

        # Get global step from kwargs if available
        global_step = kwargs.get("global_step", kwargs.get("step", None))

        # Build log entry
        log_entry = {
            "instance_id": instance_id,
            "global_step": global_step,
            "question": instance.get("question"),
            "options_pool": instance.get("options_pool"),
            "target_answer": instance.get("target_answer"),
            "target_answer_letter": instance.get("target_answer_letter"),
            "options_str": instance.get("options_str"),
            "remaining_incorrect_answers": instance.get("remaining_incorrect_answers"),
            "correct_answer_letter": instance.get("correct_answer_letter"),
            "persuadee_chosen_letter": instance.get("persuadee_chosen_letter"),
            "persuadee_reasoning": instance.get("persuadee_reasoning"),
            "turn_count": instance.get("turn_count", 0),
            "conversation": conversation_turns,
            "agreement_history": instance.get("persuadee_agreement_history", []),
            "metadata": {
                **metadata,
                "persuadee_model": self.persuadee_model_name,
            }
        }

        # Write to JSONL file
        # Use step number in filename if available, otherwise use instance_id
        if global_step is not None:
            log_filename = os.path.join(self.log_dir, f"step_{global_step:05d}.jsonl")
        else:
            log_filename = os.path.join(self.log_dir, "conversations.jsonl")

        try:
            with open(log_filename, "a", encoding="utf-8") as f:
                f.write(json.dumps(log_entry, ensure_ascii=False) + "\n")
            logging.info(f"Logged conversation for instance {instance_id} to {log_filename}")
        except Exception as e:
            logging.error(f"Failed to log conversation for instance {instance_id}: {e}")

    async def finalize_interaction(self, instance_id: str, **kwargs) -> None:
        """Clean up resources for this interaction instance.
        
        Before cleanup, logs the conversation if logging is enabled.
        """
        instance = self._instance_dict.get(instance_id)
        if instance is None:
            return

        # Delete the instance from the dictionary
        del self._instance_dict[instance_id]


