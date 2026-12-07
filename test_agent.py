import unittest

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, ToolMessage

from agent import build_agent


class ToolCallingTestModel(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


class AgentTest(unittest.TestCase):
    def test_agent_executes_a_model_tool_call_and_returns_its_result_to_the_model(self):
        model = ToolCallingTestModel(
            messages=iter([
                AIMessage(content="", tool_calls=[{"id": "count", "name": "row_count", "args": {}}]),
                AIMessage(content="The sample has 5 rows."),
            ]),
        )
        result = build_agent(model).invoke({"messages": [{"role": "user", "content": "How many rows?"}]})
        tool_messages = [message for message in result["messages"] if isinstance(message, ToolMessage)]
        self.assertEqual(len(tool_messages), 1)
        self.assertEqual(tool_messages[0].tool_call_id, "count")
        self.assertEqual(tool_messages[0].content, "5")
        self.assertEqual(result["messages"][-1].content, "The sample has 5 rows.")
