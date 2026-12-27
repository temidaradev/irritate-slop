;; Multi-machine Autolith lab config template for temidaradev/irritate-slop.
;; Copy to ~/.config/autolith/init.lisp on any machine and replace LAN IPs / ThinkPad model name.
;;
;; Launch examples (avoid --provider due to Autolith 0.79.1 upstream bug; use provider/model):
;;   AUTOLITH_LLAMA_KEY=local autolith --model desktop-b580/qwen4-35b-a3b
;;   AUTOLITH_LLAMA_KEY=local autolith --model desktop-b580/qwen4-35b-a3b-655k
;;   AUTOLITH_LLAMA_KEY=local autolith --model thinkpad-64gb/qwen4-35b-a3b-uncensored
;;   AUTOLITH_LLAMA_KEY=local autolith --model macbook-m4pro/qwen3.5-9b

(in-package #:autolith)

;; 1. Desktop: Intel Arc B580 (12 GB GDDR6) + Ryzen 7 7800X3D (32 GB RAM)
;;    Strata SYCL bmg-g21 AOT (1.3-2.1K tok/s pp, 35-42+ tok/s tg) or llama.cpp Vulkan
(register-openai-compatible-provider
 :name                         "desktop-b580"
 :description                  "Desktop Arc B580 + 7800X3D (Strata SYCL / llama.cpp Vulkan)"
 :endpoint                     "http://10.156.50.236:8080/v1/chat/completions"
 :models-endpoint              "http://10.156.50.236:8080/v1/models"
 :models                       '((:name "qwen4-35b-a3b"      :context-window 262144)
                                 (:name "qwen4-35b-a3b-655k" :context-window 655360)
                                 (:name "qwen3.5-9b"         :context-window 32768)
                                 (:name "gemma-4-12b"        :context-window 16384))
 :api-key-environment-variable "AUTOLITH_LLAMA_KEY"
 :stream-usage-p               t)

;; 2. ThinkPad: Intel Core Ultra 7 255H + Arc 140T iGPU (64 GB DDR5-5600 UMA, 80.57 GB/s)
;;    Strata SYCL UMA (295 tok/s pp, 15.5-17.0 tok/s tg, 28 GiB free RAM) or llama.cpp Vulkan
;;    LAN IP: 192.168.1.41 | Tailscale IP: 100.68.159.18 (use 127.0.0.1 locally on ThinkPad)
(register-openai-compatible-provider
 :name                         "thinkpad-64gb"
 :description                  "ThinkPad Core Ultra 7 255H 64 GB UMA (Qwen4-35B-A3B Uncensored AD-Q4_K_M / Flint v1.1)"
 :endpoint                     "http://192.168.1.41:8080/v1/chat/completions"
 :models-endpoint              "http://192.168.1.41:8080/v1/models"
 :models                       '((:name "qwen4-35b-a3b-uncensored" :context-window 262144)
                                 (:name "flint-v1.1"               :context-window 262144))
 :api-key-environment-variable "AUTOLITH_LLAMA_KEY"
 :stream-usage-p               t)

;; 3. MacBook Pro: Apple M4 Pro (24 GB unified RAM, ~273 GB/s Metal)
;;    Use 127.0.0.1 when running locally on the MacBook, or its LAN IP from other machines
(register-openai-compatible-provider
 :name                         "macbook-m4pro"
 :description                  "MacBook Pro M4 Pro 24 GB (fast local Metal models)"
 :endpoint                     "http://<MACBOOK_IP>:8080/v1/chat/completions"
 :models-endpoint              "http://<MACBOOK_IP>:8080/v1/models"
 :models                       '((:name "qwen3.5-9b"  :context-window 32768)
                                 (:name "gemma-4-12b" :context-window 16384))
 :api-key-environment-variable "AUTOLITH_LLAMA_KEY"
 :stream-usage-p               t)
