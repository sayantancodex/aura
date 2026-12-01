from aura.brain import Brain


def main():
    print("AURA — Artificial Unified Reasoning Architecture")
    print("Commands: /state, /feelings, /drives, /memories, /facts, /thoughts, /sleep, /quit")
    brain = Brain()
    brain.start_background()
    try:
        while True:
            try:
                text = input("\nYou: ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not text:
                continue
            cmd = text.lower()
            if cmd in ("/quit", "/exit"):
                break
            if cmd == "/state":
                feel = brain.feelings.snapshot()
                print("Affect:", brain.affect.snapshot())
                print("Feelings:", feel["primary"], "| top:", feel["active_feelings"][:4])
                print("Drives:", brain.drives.snapshot())
                print("Self model:", brain.self_model.snapshot())
                print("Basal ganglia:", brain.basal_ganglia.snapshot())
                print("Background:", brain.background.counts)
                if brain.last_trace:
                    print("Last cycle:", brain.last_trace)
                continue
            if cmd == "/feelings":
                feel = brain.feelings.snapshot(top_n=10)
                print(
                    f"Primary: {feel['primary']} | Secondary: {feel['secondary']} | "
                    f"Mixed: {feel['mixed']} | Taxonomy: {feel['taxonomy_categories']} categories / {feel['taxonomy_entries']} entries"
                )
                for item in feel["active_feelings"]:
                    print(f"  - {item['name']} ({item['intensity']:.2f}) [{', '.join(item['categories'])}]")
                continue
            if cmd == "/drives":
                print("Drives:", brain.drives.snapshot())
                print("Neuromodulation:", brain.affect.modulate(brain.drives.state).to_dict())
                continue
            if cmd == "/memories":
                for ep in brain.memory.recent(limit=6):
                    print(f"[#{ep['id']}] imp={ep['importance']:.2f} val={ep['valence']:+.2f} | {ep['user_text'][:70]}")
                continue
            if cmd == "/facts":
                for fact in brain.neocortex.list_facts(limit=10):
                    print(f"[{fact['category']}:{fact['subject']}] ({fact['confidence']:.2f}) {fact['fact']}")
                continue
            if cmd == "/thoughts":
                for th in brain.background.pending_thoughts(limit=5, consume=False):
                    print(f"[{th['kind']}] sal={th['salience']:.2f} | {th['content']}")
                continue
            if cmd == "/sleep":
                print("Sleep consolidation:", brain.sleep())
                continue
            try:
                print("\nAURA:", brain.process(text))
            except Exception as e:
                print("\n[AURA error]", e)
    finally:
        brain.shutdown()


if __name__ == "__main__":
    main()
