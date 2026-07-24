from __future__ import annotations

from problems.problem1.run import main as run_problem1
from problems.problem2.run import main as run_problem2
from problems.problem3.run import main as run_problem3
from problems.problem4.run import main as run_problem4


def main() -> None:
    print("[1/4] 运行问题1...")
    run_problem1()
    print("[2/4] 运行问题2...")
    run_problem2()
    print("[3/4] 运行问题3...")
    run_problem3()
    print("[4/4] 运行问题4...")
    run_problem4()
    print("问题1至问题4全部复跑成功。")


if __name__ == "__main__":
    main()
