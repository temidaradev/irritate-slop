(in-package #:autolith)

(register-openai-compatible-provider
 :name                         "local-llama"
 :description                  "Local llama.cpp server on Intel Arc B580 + Ryzen 7 7800X3D"
 :endpoint                     "http://127.0.0.1:8080/v1/chat/completions"
 :models-endpoint              "http://127.0.0.1:8080/v1/models"
 :models                       '((:name "qwen4-35b-a3b" :context-window 262144)
                                 (:name "qwen3.5-9b"    :context-window 32768)
                                 (:name "gemma-4-12b"   :context-window 16384))
 :api-key-environment-variable "AUTOLITH_LLAMA_KEY"
 :stream-usage-p               t)
