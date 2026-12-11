import json
import os
from typing import Any

import torch
from absl import logging
import random

from model.tts.data.data_utils import load_wav


class TtsSampleDataset(torch.utils.data.Dataset):
    """Dataset for jsonl samples containing transcript/wav_path/duration fields."""

    def __init__(self, jsonl_path: str, sample_rate: int = 16000, tokenizer = None, max_seq_len: int = 4096, downsample_rate: int = 320, min_duration: float = 0.0):
        if not jsonl_path.endswith(".jsonl"):
            raise ValueError(f"Expected a .jsonl file, got: {jsonl_path}")
        if not os.path.exists(jsonl_path):
            raise FileNotFoundError(f"Dataset file not found: {jsonl_path}")
            
        assert tokenizer is not None, "tokenizer is required"
        self.tokenizer = tokenizer
        self._jsonl_path = jsonl_path
        self._sample_rate = sample_rate
        self.downsample_rate = downsample_rate
        self.min_duration = min_duration
        self.items = self._load_jsonl(jsonl_path)
        self.dataset_name = self._extract_dataset_name(self._jsonl_path)
        self.max_seq_len = max_seq_len
        # Records that already contain a same-speaker ref pair (ref_wav_path/...).
        self.use_paired_ref = bool(self.items) and self.items[0].get("ref_wav_path") is not None
        ########### build speaker grouping with different rules for different datasets ############
        if self.use_paired_ref:
            self.speaker_groups = {}
        elif self.dataset_name in ["LibriTTS_r", "Emilia_EN", "Emilia_ZH", "MLS_english"]:
            self.speaker_groups = self._build_speaker_grouping(self.items)
        else:
            self.speaker_groups = self._build_speaker_grouping_ft_dataset(self.items)

        logging.info(
            "Loaded TtsSampleDataset from %s with %d samples (sr=%d) and "
            "downsample_rate=%d (use_paired_ref=%s).",
            self._jsonl_path,
            len(self),
            self._sample_rate,
            self.downsample_rate,
            self.use_paired_ref,
        )

    def _extract_dataset_name(self,_jsonl_path: str) -> str:
        if "LibriTTS_r" in _jsonl_path:
            return "LibriTTS_r"
        elif "Emilia_EN" in _jsonl_path:
            return "Emilia_EN"
        elif "Emilia_ZH" in _jsonl_path:
            return "Emilia_ZH"
        elif "MLS_english" in _jsonl_path:
            return "MLS_english"
        elif "eval_EN" in _jsonl_path:
            return "LibriTTS_r"
        else:
            return "Fine_Tuning_Datasets" 
            # raise ValueError(f"Unknown dataset name: {self._jsonl_path}")

    def _extract_speaker_id(self, wav_path: str) -> str:

        ## e.g. /speech/speech_data/tts_data/public/LibriTTS-r/wavs/dev.clean/2428/83699/2428_83699_000007_000000.wav -> 2428
        if self.dataset_name=="LibriTTS_r":
            return wav_path.split("/")[-3]  
        elif self.dataset_name=="Emilia_EN":
            return "_".join(wav_path.split("/")[-1].split("_")[:3])
        elif self.dataset_name=="Emilia_ZH":
            return "_".join(wav_path.split("/")[-1].split("_")[:3])
        elif self.dataset_name=="MLS_english":
            return wav_path.split("/")[-3]
        else:
            raise ValueError(f"Unknown dataset name: {self.dataset_name}")

    def _build_speaker_grouping(self, items):
        speaker_groups = {}
        for idx, item in enumerate(items):
            wav_path = item["wav_path"]
            speaker_id = self._extract_speaker_id(wav_path)
            if speaker_id not in speaker_groups:
                speaker_groups[speaker_id] = []
            speaker_groups[speaker_id].append(idx)
        return speaker_groups

    def _build_speaker_grouping_ft_dataset(self, items):
        speaker_groups = {}
        for idx, item in enumerate(items):
            speaker_id = item["speaker"]
            if speaker_id not in speaker_groups:
                speaker_groups[speaker_id] = []
            speaker_groups[speaker_id].append(idx)
        return speaker_groups


    def _load_jsonl(self, json_path):
        items = []
        with open(json_path, "r", encoding="utf-8") as f:
            for line_idx, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue

                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue

                wav_path = obj.get("wav_path")
                transcript = obj.get("transcript")
                duration = obj.get("duration")

                ### adapted for fine-tuning dataset with speaker field
                speaker = obj.get("speaker", None)
                # Pre-paired same-speaker reference (new high_similarity format).
                ref_wav_path = obj.get("ref_wav_path", None)
                ref_transcript = obj.get("ref_transcript", None)
                ref_duration = obj.get("ref_duration", None)

                if wav_path is None or transcript is None:
                    continue

                items.append(
                    {
                        "wav_path": wav_path,
                        "transcript": transcript,
                        "duration": duration,
                        "speaker": speaker,
                        "ref_wav_path": ref_wav_path,
                        "ref_transcript": ref_transcript,
                        "ref_duration": ref_duration,
                    }
                )
        return items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        if idx >= len(self) or idx < 0:
            raise IndexError(f"Index {idx} is out of range.")

        record = self.items[idx]

        wav_path = record["wav_path"]
        transcript = record["transcript"]
        duration = record["duration"]

        text_code_len = len(self.tokenizer.encode(transcript, add_special_tokens=False))

        # if duration<self.min_duration:
        #     return self.__getitem__(idx+1)

        try:
            wav, sr = load_wav(wav_path, target_sample_rate=self._sample_rate)
            duration = float(duration)
        except Exception as e:
            logging.error("Error loading wav file %s: %s", wav_path, e)
            return self.__getitem__((idx + 1) % len(self))

        pad_for_wav = (self.downsample_rate - (wav.shape[1] % self.downsample_rate)) % self.downsample_rate
        if pad_for_wav > 0:
            wav = torch.nn.functional.pad(wav, (0, pad_for_wav))
        code_len = wav.shape[1]//self.downsample_rate

        #### build reference wavs
        if self.use_paired_ref:
            # One record already contains a same-speaker (wav, ref_wav) pair.
            ref_wav_path = record["ref_wav_path"]
            ref_transcript = record["ref_transcript"]
            ref_duration = record["ref_duration"]
            if ref_wav_path is None or ref_transcript is None:
                return self.__getitem__((idx + 1) % len(self))
        else:
            if self.dataset_name in ["LibriTTS_r", "Emilia_EN", "Emilia_ZH", "MLS_english"]:
                speaker_id = self._extract_speaker_id(wav_path)
            else:
                speaker_id = record["speaker"]

            if len(self.speaker_groups[speaker_id])>1:
                temp_pool = [x for x in self.speaker_groups[speaker_id] if x != idx]
                reference_wavs_idx = random.choice(temp_pool)
                while self.items[reference_wavs_idx]["duration"]<3.0 and len(temp_pool)>1:
                    temp_pool.remove(reference_wavs_idx)
                    reference_wavs_idx = random.choice(temp_pool)
            else:
                reference_wavs_idx = idx

            ref_wav_path = self.items[reference_wavs_idx]["wav_path"]
            ref_transcript = self.items[reference_wavs_idx]["transcript"]
            ref_duration = self.items[reference_wavs_idx]["duration"]

        try:
            ref_wav, _ = load_wav(ref_wav_path, target_sample_rate=self._sample_rate)
            ref_duration = float(ref_duration)

            ref_text_code_len = len(self.tokenizer.encode(ref_transcript, add_special_tokens=False))

            pad_for_ref_wav = (self.downsample_rate - (ref_wav.shape[1] % self.downsample_rate)) % self.downsample_rate
            if pad_for_ref_wav > 0:
                ref_wav = torch.nn.functional.pad(ref_wav, (0, pad_for_ref_wav))
            ref_code_len = ref_wav.shape[1]//self.downsample_rate
        
            ######## limit total length
            ######## reserve ref_speech_start_idx, ref_text_start_idx, ref_speech_end_idx, ref_text_end_idx, target_speech_start_idx, target_text_start_idx, target_speech_end_idx, target_text_end_idx
            if code_len + ref_code_len + text_code_len + ref_text_code_len + 15> self.max_seq_len:
                return self.__getitem__((idx + 1) % len(self))

        except Exception as e:
            logging.error("Error loading ref wav file %s: %s", ref_wav_path, e)
            ref_wav = wav
            ref_transcript = transcript
            ref_duration = duration
            ref_code_len = code_len
            ref_wav_path = wav_path

        return {
            "transcript": transcript,
            "wav": wav,
            "duration": duration,
            "code_len": code_len, 
            "wav_path": wav_path,
            "ref_wav": ref_wav,
            "ref_transcript": ref_transcript,
            "ref_duration": ref_duration,
            "ref_code_len": ref_code_len,
            "ref_wav_path": ref_wav_path
        }


if __name__ == "__main__":
    raise SystemExit(
        "TtsSampleDataset smoke test requires an explicit jsonl path; "
        "Hojo-TTS-Light-V2 does not ship external training data paths."
    )
        print("--------------------------------")
    exit()