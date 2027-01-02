import json
import unittest

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, ToolMessage

from agent import build_agent, build_workflow


class ToolCallingTestModel(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


class AgentTest(unittest.TestCase):
    def test_agent_can_measure_correlation_via_a_tool_call(self):
        model = ToolCallingTestModel(messages=iter([
            AIMessage(content="", tool_calls=[{
                "id": "correlation",
                "name": "numeric_correlation",
                "args": {"first_column": "orders", "second_column": "revenue"},
            }]),
            AIMessage(content="Orders and revenue are positively correlated across three complete rows."),
        ]))
        result = build_workflow(model).invoke({"messages": [{"role": "user", "content": "Are orders and revenue correlated?"}]})
        message = next(m for m in result["messages"] if isinstance(m, ToolMessage))
        self.assertEqual(json.loads(message.content)["paired_rows"], 3)
        self.assertEqual(result["tools_used"], [{"name": "numeric_correlation", "status": "success"}])

    def test_agent_can_discover_columns_without_guessing_a_name(self):
        model = ToolCallingTestModel(messages=iter([
            AIMessage(content="", tool_calls=[{"id": "schema", "name": "describe_columns", "args": {}}]),
            AIMessage(content="Orders and revenue are numeric."),
        ]))
        result = build_agent(model).invoke({"messages": [{"role": "user", "content": "Which columns are numeric?"}]})
        tool_message = next(message for message in result["messages"] if isinstance(message, ToolMessage))
        self.assertEqual(tool_message.tool_call_id, "schema")
        self.assertEqual(json.loads(tool_message.content)["columns"][1]["type"], "numeric")

    def test_agent_passes_two_column_arguments_to_the_grouped_tool(self):
        model = ToolCallingTestModel(
            messages=iter([
                AIMessage(content="", tool_calls=[{
                    "id": "grouped",
                    "name": "grouped_numeric_summary",
                    "args": {"group_column": "region", "value_column": "revenue"},
                }]),
                AIMessage(content="North's total revenue was 660."),
            ]),
        )
        result = build_agent(model).invoke({"messages": [{"role": "user", "content": "Total revenue by region?"}]})
        tool_message = next(message for message in result["messages"] if isinstance(message, ToolMessage))
        self.assertEqual(tool_message.tool_call_id, "grouped")
        groups = json.loads(tool_message.content)["groups"]
        self.assertEqual(groups["North"]["total"], 660)
        self.assertIsNone(groups["East"]["total"])
        self.assertEqual(groups["East"]["missing_value_rows"], 1)

    def test_agent_passes_an_exact_category_filter_to_the_numeric_tool(self):
        model = ToolCallingTestModel(messages=iter([
            AIMessage(content="", tool_calls=[{
                "id": "filtered",
                "name": "numeric_summary",
                "args": {"column": "revenue", "filter_column": "region", "filter_value": "North"},
            }]),
            AIMessage(content="North's median revenue was 330."),
        ]))
        result = build_agent(model).invoke({"messages": [{"role": "user", "content": "Median revenue for North?"}]})
        tool_message = next(message for message in result["messages"] if isinstance(message, ToolMessage))
        summary = json.loads(tool_message.content)
        self.assertEqual((summary["median"], summary["matched_rows"]), (330, 2))

    def test_agent_can_call_category_counts_with_a_column(self):
        model = ToolCallingTestModel(
            messages=iter([
                AIMessage(content="", tool_calls=[
                    {"id": "regions", "name": "category_counts", "args": {"column": "region"}},
                ]),
                AIMessage(content="North has two rows."),
            ]),
        )
        result = build_agent(model).invoke({"messages": [{"role": "user", "content": "Count rows by region."}]})
        tool_message = next(message for message in result["messages"] if isinstance(message, ToolMessage))
        self.assertEqual(tool_message.tool_call_id, "regions")
        self.assertEqual(json.loads(tool_message.content)["counts"]["North"], 2)
        self.assertEqual(result["messages"][-1].content, "North has two rows.")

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

    def test_workflow_finalizes_an_answer_after_a_tool_call(self):
        model = ToolCallingTestModel(messages=iter([
            AIMessage(content="", tool_calls=[{"id": "count", "name": "row_count", "args": {}}]),
            AIMessage(content="The sample has 5 rows."),
        ]))
        workflow = build_workflow(model)
        result = workflow.invoke({"messages": [{"role": "user", "content": "How many rows?"}]})
        self.assertEqual(result["answer"], "The sample has 5 rows.")
        self.assertEqual(result["tools_used"], [{"name": "row_count", "status": "success"}])
        self.assertEqual([m.content for m in result["messages"] if isinstance(m, ToolMessage)], ["5"])

    def test_workflow_marks_rejected_tool_arguments_as_errors(self):
        model = ToolCallingTestModel(messages=iter([
            AIMessage(content="", tool_calls=[{"id": "bad", "name": "numeric_summary", "args": {"column": "sales"}}]),
            AIMessage(content="", tool_calls=[{"id": "good", "name": "numeric_summary", "args": {"column": "revenue"}}]),
            AIMessage(content="Revenue totals 1060."),
        ]))
        result = build_workflow(model).invoke({"messages": [{"role": "user", "content": "Total sales?"}]})
        self.assertEqual([tool["status"] for tool in result["tools_used"]], ["error", "success"])

    def test_workflow_reports_no_tool_evidence_for_a_direct_answer(self):
        model = ToolCallingTestModel(messages=iter([AIMessage(content="Please ask a question about the sample.")]))
        result = build_workflow(model).invoke({"messages": [{"role": "user", "content": "Hello"}]})
        self.assertEqual(result["tools_used"], [])

    def test_workflow_retries_an_empty_reply_once(self):
        call = AIMessage(content="", tool_calls=[{"id": "count", "name": "row_count", "args": {}}])
        for replies, answer, tools in (
            (["", call, "5 rows."], "5 rows.", [{"name": "row_count", "status": "success"}]),
            (["", ""], "The model returned no text answer.", []),
        ):
            model = ToolCallingTestModel(messages=iter(replies))
            result = build_workflow(model).invoke({"messages": [{"role": "user", "content": "How many rows?"}]})
            self.assertEqual((result["answer"], result["tools_used"]), (answer, tools))
