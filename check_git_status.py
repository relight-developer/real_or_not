import subprocess
import sys

def run_git_command(cmd):
    """运行 git 命令并返回输出"""
    try:
        result = subprocess.run(
            cmd, 
            shell=True, 
            cwd=r'c:\Users\qianping\Desktop\doc\research\real_or_not',
            capture_output=True, 
            text=True,
            encoding='utf-8'
        )
        return result.stdout, result.stderr, result.returncode
    except Exception as e:
        return None, str(e), -1

print("=" * 60)
print("Git 仓库状态检查")
print("=" * 60)

# 检查是否是 git 仓库
stdout, stderr, code = run_git_command('git rev-parse --git-dir')
if code != 0:
    print("\n❌ 这不是一个 git 仓库")
    sys.exit(1)
else:
    print("\n✓ Git 仓库已初始化")

# 查看提交历史
print("\n" + "=" * 60)
print("最近的提交记录:")
print("=" * 60)
stdout, stderr, code = run_git_command('git log --oneline -5')
if code == 0 and stdout.strip():
    print(stdout)
else:
    print("还没有提交记录")

# 查看当前状态
print("\n" + "=" * 60)
print("当前状态:")
print("=" * 60)
stdout, stderr, code = run_git_command('git status --short')
if code == 0:
    if stdout.strip():
        print(stdout)
    else:
        print("✓ 工作区干净，所有更改已提交")
else:
    print(f"Error: {stderr}")

# 统计文件
stdout, stderr, code = run_git_command('git ls-files')
if code == 0:
    files = stdout.strip().split('\n') if stdout.strip() else []
    print(f"\n✓ 已跟踪的文件数量: {len(files)}")

print("\n" + "=" * 60)
