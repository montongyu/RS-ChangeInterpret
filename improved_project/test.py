"""测试集统一入口：默认评价 test 划分，满足 `python test.py --checkpoint ...` 命令规范。"""
from evaluate import main as evaluate_main


def main(argv=None):
    evaluate_main(argv=argv, default_split='test')


if __name__ == '__main__':
    main()
