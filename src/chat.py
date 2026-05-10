import sys
import os

_current_dir = os.path.dirname(os.path.abspath(__file__))
if _current_dir not in sys.path:
    sys.path.insert(0, _current_dir)

from search import search_prompt


def main():
    print("=" * 50)
    print("Agente RAG - Desafio MBA Full Cycle")
    print("=" * 50)
    print("Digite sua pergunta sobre o PDF.")
    print("Comandos para sair: sair, exit, quit")
    print("=" * 50)

    while True:
        try:
            user_input = input("\nPERGUNTA: ").strip()

            if not user_input:
                continue

            if user_input.lower() in ("sair", "exit", "quit"):
                print("Encerrando. Ate logo!")
                break

            resposta = search_prompt(user_input)
            print(f"RESPOSTA: {resposta}")

        except KeyboardInterrupt:
            print("\nEncerrando. Ate logo!")
            break
        except Exception as e:
            print(f"ERRO: {e}")


if __name__ == "__main__":
    main()