from services.memory.memory_manager import MemoryManager

memory = MemoryManager()

print("Storing memory...")
memory.observe("My name is Somu. Remember that.")

print("\nRecall for: What's my name?")
print(memory.build_context("What's my name?"))

print("\nRaw search results:")
print(memory.recall("What's my name?"))