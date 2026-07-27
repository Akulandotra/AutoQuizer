from pathlib import Path

from langgraph.graph import StateGraph

from agent.config import Settings
from agent.openai_service import OpenAIStudyHelper
from agent.schemas import PipelineState


class VideoQuizPipeline:

    def _init_(self, settings: Settings):
        self.settings = settings
        self.ai = OpenAIStudyHelper(settings)
        self.graph = self._build_graph()

    def _build_graph(self):
        builder = StateGraph(PipelineState)
        builder.add_node("transcribe", self._transcribe_node)
        builder.add_node("notes", self._notes_node)
        builder.add_node("quiz", self._quiz_node)
        builder.add_node("summary", self._summary_node)

    def _transcribe_node(self, state: PipelineState):
        video_path = Path(state["video_path"])
        transcript = self.ai.transcribe(video_path)
        return {
            "transcript": transcript,
        }

    def _notes_node(self, state: PipelineState):
        notes = self.ai.create_notes(state["transcript"])
        return {"notes": notes}

    def _summary_node(self, state: PipelineState):
        summary = self.ai.create_summary(state["transcript"], state["notes"])
        return {"summary": summary}


    def _quiz_node(self, state: PipelineState):
        quiz = self.ai.create_quiz(state["transcript"], state["notes"])
        return {"quiz": quiz}    
    