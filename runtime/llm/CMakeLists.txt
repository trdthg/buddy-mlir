# Model-agnostic LLM runtime utilities: text generation loop, interactive REPL,
# perplexity.
add_library(buddy_runtime_llm STATIC
  TextGeneration.cpp
  ServingGeneration.cpp
  InteractiveSession.cpp
  Perplexity.cpp
)

target_include_directories(buddy_runtime_llm PUBLIC
  ${BUDDY_SOURCE_DIR}/runtime/include
)

target_link_libraries(buddy_runtime_llm PUBLIC
  buddy_runtime_core
)

target_compile_features(buddy_runtime_llm PUBLIC cxx_std_17)
