import argparse

from app.config import NLI_REVISION_SUPPORT_THRESHOLD

from models.model_manager import (
    model_manager
)

from engines.audio_engine import (  
    AudioEngine
)

from engines.speech_engine import (
    SpeechEngine
)

from engines.affect_engine import (
    AffectEngine
)

from engines.memory_engine import (
    MemoryEngine
)

from engines.llm_engine import (
    LLMEngine
)

from engines.rag_engine import (
    RAGEngine
)

from engines.nli_engine import (
    NLIEngine
)

from engines.safety_engine import (
    SafetyEngine
)

from engines.tts_engine import (
    TTSEngine
)


class EVA:

    def __init__(self):

        print()
        print("=" * 60)
        print("INITIALIZING EVA V5")
        print("=" * 60)

        # --------------------------------------------
        # Models
        # --------------------------------------------

        model_manager.load_all()

        # --------------------------------------------
        # Engines
        # --------------------------------------------

        self.audio_engine = (
            AudioEngine()
        )

        self.speech_engine = (
            SpeechEngine(
                model_manager
            )
        )

        # The experimental EmotionModel has no trained checkpoint. The active
        # web flow uses AffectEngine's pretrained text/audio classifiers.
        self.emotion_engine = None

        self.affect_engine = AffectEngine()

        self.safety_engine = SafetyEngine()

        self.memory_engine = (
            MemoryEngine()
        )

        self.llm_engine = (
            LLMEngine(
                model_manager
            )
        )

        self.rag_engine = (
            RAGEngine()
        )

        # Loads the DeBERTa NLI weights lazily, only when evidence is present.
        self.nli_engine = NLIEngine()

        self.tts_engine = (
            TTSEngine()
        )

        print()
        print("EVA V5 READY")
        print("=" * 60)

    def generate_response(
        self,
        user_message,
        conversation_history,
        retrieved,
        rag_context,
        response_style="standard",
    ):
        """Apply safety checks, generate a reply, then run NLI review."""
        input_safety = self.safety_engine.check_user_request(user_message)
        if input_safety["action"] != "allow":
            response = self.safety_engine.safe_response(input_safety["category"])
            return response, self._safety_handled_verification(
                stage="input",
                action=input_safety["action"],
                category=input_safety["category"],
            )

        response = self.llm_engine.generate(
            user_message=user_message,
            conversation_history=conversation_history,
            rag_context=rag_context,
            response_style=response_style,
        )
        output_safety = self.safety_engine.check_assistant_response(response)
        if not output_safety["safe"]:
            response = self.safety_engine.safe_response(output_safety["category"])
            return response, self._safety_handled_verification(
                stage="output",
                action="replaced",
                category=output_safety["category"],
            )

        verification = self.nli_engine.check(
            response,
            retrieved=retrieved,
            history=conversation_history,
        )
        verification["safety"] = {"status": "passed"}
        low_document_support = (
            bool(retrieved)
            and verification.get("support_ratio") is not None
            and verification["support_ratio"] < NLI_REVISION_SUPPORT_THRESHOLD
        )
        if (
            verification.get("status") != "potential_conflict"
            and not low_document_support
        ):
            verification["revision_attempted"] = False
            return response, verification

        revised = self.llm_engine.revise(
            user_message=user_message,
            draft=response,
            verification=verification,
            conversation_history=conversation_history,
            rag_context=rag_context,
            response_style=response_style,
        )
        if not revised.strip():
            verification["revision_attempted"] = True
            verification["revision_status"] = "failed"
            return response, verification

        revised_safety = self.safety_engine.check_assistant_response(revised)
        if not revised_safety["safe"]:
            safe_response = self.safety_engine.safe_response(revised_safety["category"])
            return safe_response, self._safety_handled_verification(
                stage="revised_output",
                action="replaced",
                category=revised_safety["category"],
            )

        revised_verification = self.nli_engine.check(
            revised,
            retrieved=retrieved,
            history=conversation_history,
        )
        revised_verification["safety"] = {"status": "passed"}
        revised_verification["revision_attempted"] = True
        revised_verification["revision_status"] = (
            "still_flagged"
            if revised_verification.get("status") == "potential_conflict"
            else "completed"
        )
        revised_verification["revision_reason"] = (
            "potential_conflict"
            if verification.get("status") == "potential_conflict"
            else "low_document_support"
        )
        return revised, revised_verification

    @staticmethod
    def _safety_handled_verification(stage, action, category):
        """Keep the API response shape while recording a safety intervention."""
        return {
            "status": "not_checked",
            "verdict": "not_checked",
            "message": "NLI was skipped because the safety layer handled this reply.",
            "claims_checked": 0,
            "supported_claims": 0,
            "support_ratio": None,
            "verdict_counts": {"entailment": 0, "contradiction": 0, "neutral": 0},
            "contradictions": [],
            "unsupported_claims": [],
            "safety": {
                "status": "handled",
                "stage": stage,
                "action": action,
                "category": category,
            },
        }

    def process_voice(
        self,
        input_file,
        adapt_emotion=True,
        conversation_history=None,
    ):

        # ====================================================
        # 1. AUDIO PROCESSING
        # ====================================================

        processed_file = (
            "output/processed_audio.wav"
        )

        audio = (
            self.audio_engine.preprocess(

                input_file,

                processed_file
            )
        )

        # ====================================================
        # 2. VAD
        # ====================================================

        timestamps = (
            self.speech_engine.detect_speech(
                audio
            )
        )

        # ====================================================
        # 3. SPEECH AUDIO
        # ====================================================

        # VAD can miss quiet speech, accents, or recordings with a noisy
        # microphone. Let Whisper inspect the complete recording in that case
        # instead of rejecting it before transcription is attempted.
        speech_audio = (
            self.speech_engine.extract_speech(audio, timestamps)
            if timestamps
            else audio
        )

        speech_file = (
            "output/speech_only.wav"
        )

        self.speech_engine.save_speech(

            speech_audio,

            speech_file
        )

        # ====================================================
        # 4. WHISPER
        # ====================================================

        text = (
            self.speech_engine.transcribe(
                speech_audio
            )
        )

        # A VAD-trimmed clip can also remove the first/last words. Retry the
        # original preprocessed recording before reporting a recognition
        # failure to the user.
        if not text.strip() and speech_audio is not audio:
            speech_audio = audio
            text = self.speech_engine.transcribe(speech_audio)

        if not text.strip():
            return {
                "success": False,
                "message": "I couldn't recognize any words. Move closer to the microphone, reduce background noise, and try speaking again.",
            }

        # ====================================================
        # 5. EMOTION
        # ====================================================

        affect_result = (
            self.affect_engine.analyze(
                text=text,
                audio=speech_audio
            )
            if adapt_emotion
            else self.affect_engine.analyze()
        )

        # ====================================================
        # 6. RAG
        # ====================================================

        retrieved = (
            self.rag_engine.retrieve(
                text
            )
        )

        rag_context = "\n\n".join(
            f"[Source: {document['metadata'].get('source', 'local document')}]\n{document['text']}"
            for document in retrieved
        )

        # ====================================================
        # 7. MEMORY
        # ====================================================

        history = conversation_history if conversation_history is not None else self.memory_engine.get_history()

        # ====================================================
        # 8. LLM
        # ====================================================

        response, verification = self.generate_response(
            user_message=text,
            conversation_history=history,
            retrieved=retrieved,
            rag_context=rag_context,
            response_style=(
                affect_result["response_style"]
                if adapt_emotion
                else "standard"
            ),
        )
        verification["retrieval"] = RAGEngine.describe_retrieval(retrieved)

        # ====================================================
        # 9. MEMORY UPDATE
        # ====================================================

        if conversation_history is None:
            self.memory_engine.add_conversation(text, response)

        return {

            "success":
            True,

            "transcription":
            text,

            "affect":
            affect_result,

            "response":
            response,

            "verification":
            verification
        }


def main():

    parser = argparse.ArgumentParser(
        description="Run EVA with a microphone recording or WAV input file."
    )

    input_group = parser.add_mutually_exclusive_group(
        required=True
    )

    input_group.add_argument(
        "--record-seconds",
        type=float,
        help="Record from the default microphone for this many seconds."
    )

    input_group.add_argument(
        "--input-file",
        help="Path to an existing audio file."
    )

    args = parser.parse_args()

    eva = EVA()

    if args.record_seconds is not None:

        input_file = "output/recorded_audio.wav"

        print(
            f"\nRecording for {args.record_seconds:g} seconds. "
            "Speak now..."
        )

        eva.audio_engine.record_microphone(
            input_file,
            args.record_seconds
        )

        print("Recording complete. Processing audio...")

    else:
        input_file = args.input_file

    result = eva.process_voice(input_file)

    if not result["success"]:
        print(f"\nEVA: {result['message']}")
        return

    print(f"\nYou: {result['transcription']}")
    print(f"EVA: {result['response']}")

    print("\nEVA is speaking...")
    eva.tts_engine.speak(result["response"], play=True)


if __name__ == "__main__":

    main()
