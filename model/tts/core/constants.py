# Training-time constants.
LOSS_IGNORE_TOKEN_ID = -100

# Tokenization.
SPEECH_TOKEN_PATTERN = "[{}]" # "<|s_{}|>"
SPEECH_START_TOKEN = "[speech_start]" # "<|speech_start|>"
SPEECH_END_TOKEN = "[speech_end]" # "<|speech_end|>"
AUDIO_SLOT_TOKEN = "[audio_slot]"
TEXT_PROMPT_START_TOKEN = "[text_prompt_start]" # "<|text_prompt_start|>"
TEXT_PROMPT_END_TOKEN = "[text_prompt_end]" # "<|text_prompt_end|>"
REF_TEXT_START_TOKEN = "[ref_text_start]"
REF_TEXT_END_TOKEN = "[ref_text_end]"
TARGET_TEXT_START_TOKEN = "[target_text_start]"
TARGET_TEXT_END_TOKEN = "[target_text_end]"
VOICE_DESCRIPTION_START_TOKEN = "[voice_description_start]" # "<|voice_description_start|>"
VOICE_DESCRIPTION_END_TOKEN = "[voice_description_end]" # "<|voice_description_end|>"
SOUND_EFFECT_START_TOKEN = "[sound_effect_start]" # "<|sound_effect_start|>"
SOUND_EFFECT_END_TOKEN = "[sound_effect_end]" # "<|sound_effect_end|>"
REF_SPEECH_START_TOKEN = "[ref_speech_start]"
REF_SPEECH_END_TOKEN = "[ref_speech_end]"
TARGET_SPEECH_START_TOKEN = "[target_speech_start]"
TARGET_SPEECH_END_TOKEN = "[target_speech_end]"
END_HEADER_ID = "[end_header_id]" # "<|end_header_id|>"

# File names.
CONFIG_FILE_NAME = "training_config.json"

# Audio.
CODEC_TOKENS_RATE = 12.5
CODEC_SAMPLE_RATE = 24000

# Splits.
TRAIN_SPLIT = "train"
VAL_SPLIT = "val"

# vLLM related constants.
DEFAULT_MODEL_INSTRUCTION = "Convert the text to speech:"

# Metrics.
TOTAL_SOURCE = "total"

# Reward functions.
WER_REWARD_FUNC = "WERRewardFunc"
DNSMOS_REWARD_FUNC = "DNSMOSRewardFunc"
SIMILARITY_REWARD_FUNC = "SimilarityRewardFunc"

# 21 nonverbal tokens.
NONVERBAL_TOKENS = [
    "<breathe>",
    "<burp>",
    "<chew>",
    "<clear_throat>",
    "<cough>",
    "<cry>",
    "<gasp>",
    "<grunt>",
    "<hiccup>",
    "<laugh>",
    "<moan>",
    "<pant>",
    "<scream>",
    "<sigh>",
    "<sing>",
    "<slurp>",
    "<sneeze>",
    "<sniff>",
    "<snort>",
    "<whistle>",
    "<yawn>",
]
