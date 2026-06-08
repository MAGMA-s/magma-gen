import subprocess

commands = [
    [
        "python3",
        "-m",
        "magma_gen.launch_many",
        "--config",
        "magma-gen-dev/src/magma_gen/launch_many-exp2.json"
    ],
    [
        "python3",
        "-m",
        "magma_gen.launch_many",
        "--config",
        "magma-gen-dev/src/magma_gen/launch_many.json"
    ],
]

failed_commands = []

for i, cmd in enumerate(commands, start=1):
    print(f"\n=== Lancement commande {i} ===")
    print(" ".join(cmd))

    process = subprocess.Popen(cmd)

    return_code = process.wait()

    if return_code != 0:
        print(f"Commande {i} échouée avec code {return_code}")
        failed_commands.append((i, return_code))
        continue

print("\nToutes les commandes sont terminées.")

if failed_commands:
    print("\nRésumé des erreurs :")
    for i, code in failed_commands:
        print(f" - Commande {i} -> code {code}")