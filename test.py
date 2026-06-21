import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif']=['SimHei']    # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False    # 用来显示负号

# 12色高辨识度调色板
vivid_12 = [
    '#1f77b4',  # 蓝
    '#ff7f0e',  # 橙
    '#2ca02c',  # 绿
    '#d62728',  # 红
    '#9467bd',  # 紫
    '#8c564b',  # 棕
    '#e377c2',  # 粉
    '#7f7f7f',  # 灰
    '#bcbd22',  # 黄绿
    '#17becf',  # 青
    '#e6550d',  # 橙红
    '#756bb1'   # 蓝紫
]

#***********数据读取与预处理***********
#将数据类型设置为float，使用正则表达式作为分隔符来处理空格分隔的文件。
df = pd.read_csv(r"D:\Rao\data\work\database\pandas\newer_train\f4999-main\pandas练习题数据集\wind.csv",dtype=float,sep='\s+')
df.index = pd.date_range(start='1961-01-01', end='1978-12-31', freq='D')
df.drop(columns=['Yr','Mo','Dy'], inplace=True)
#***********数据探索***********
# print(df.head(3))
# print(df.info())
# print(df.describe())
for i in df.columns:
    print(f"地方:{i} 缺失值比例： {df[i].isnull().sum()/len(df):.2%} ")

#***********数据清洗***********
choice = input("是否填充缺失值?(y/n)")
if choice.lower() == 'y':
    print("使用线性插值填充缺失值。")
    df.interpolate(method='linear', inplace=True)
    print("保存为wind_fillna.csv")
    df.to_csv(r"D:\Rao\data\work\database\pandas\newer_train\f4999-main\pandas练习题数据集\wind_fillna.csv")

elif choice.lower() == 'n':
    print("删去缺失值。")
    df.dropna(inplace=True)
    print("保存为wind_dropna.csv")
    df.to_csv(r"D:\Rao\data\work\database\pandas\newer_train\f4999-main\pandas练习题数据集\wind_dropna.csv")

else:
    print("无效输入，默认不填充缺失值。")
    df.dropna(inplace=True)
    print("保存为wind_dropna.csv")
    df.to_csv(r"D:\Rao\data\work\database\pandas\newer_train\f4999-main\pandas练习题数据集\wind_dropna.csv")

# print(df.describe())

#***********数据可视化***********
#各城市年均风速变化趋势
fig, ax = plt.subplots(nrows=3, ncols=4, figsize=(14, 8))
fig.suptitle('各城市年均风速变化趋势 (1961-1978)', fontsize=16, fontweight='bold')
all_mean = df.groupby([df.index.year]).mean()
for i, column in enumerate(df.columns):
    row = i // 4
    col = i % 4
    all_mean[column].plot(ax=ax[row, col], marker='o', color=vivid_12[i])
    ax[row, col].set_title(f'城市{column}年均风速变化趋势', fontsize=10)
    ax[row, col].set_xlabel('年份', fontsize=8)
    ax[row, col].set_ylabel('年均风速 (节)', fontsize=8)
    ax[row, col].grid(True, linestyle='--', alpha=0.5)
plt.tight_layout(pad=1.0, h_pad=0.1, w_pad=2)
plt.show()

#城市RPT各季度平均风速变化趋势
RPT_quarter = df['RPT'].resample('QE').mean()
RPT_quarter_1 = RPT_quarter.loc[RPT_quarter.index.month == 3]
RPT_quarter_2 = RPT_quarter.loc[RPT_quarter.index.month == 6]
RPT_quarter_3 = RPT_quarter.loc[RPT_quarter.index.month == 9]
RPT_quarter_4 = RPT_quarter.loc[RPT_quarter.index.month == 12]

RPT_quarter_1.plot(figsize=(14, 6),marker='o')
RPT_quarter_2.plot(figsize=(14, 6),marker='o')
RPT_quarter_3.plot(figsize=(14, 6),marker='o')
RPT_quarter_4.plot(figsize=(14, 6),marker='o')
plt.title('城市RPT各季度平均风速变化趋势 (1961-1978)', fontsize=15)
plt.xlabel('年份', fontsize=12)
plt.ylabel('季均风速 (节)', fontsize=12)
plt.grid(True, linestyle='--', alpha=0.5)
plt.legend(title='季度', bbox_to_anchor=(1.05, 1), loc='upper left',labels=['第一季度','第二季度','第三季度','第四季度'])
plt.tight_layout()
plt.show()

#各城市各季度平均风速
city_quarter = df.groupby([df.index.quarter]).mean()
city_quarter.T.plot.bar( figsize=(14, 6), color=vivid_12, rot=0, edgecolor='black', linewidth=0.5)
plt.xlabel('城市', fontsize=12)
plt.ylabel('季均风速 (节)', fontsize=12)
plt.legend(title='季度', bbox_to_anchor=(1.02, 1), loc='upper left',labels=['第一季度','第二季度','第三季度','第四季度'])
plt.title('各城市各季度平均风速', fontsize=15)
plt.grid(axis='y', linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()

#1961年城市RPT风速分布直方图
RPT_1961 = df.loc['1961-01-01':'1961-12-31','RPT']
RPT_1961.index = range(1, len(RPT_1961)+1)
ax = RPT_1961.plot.hist(bins=30, figsize=(14, 6), edgecolor='black', linewidth=0.5, alpha=0.7)
ax.axvline(RPT_1961.median(), color='red', linestyle='--', linewidth=1.5, label=f'中位数: {RPT_1961.median():.1f}')
ax.axvline(RPT_1961.mean(), color='purple', linestyle='--', linewidth=1.5, label=f'均值: {RPT_1961.mean():.1f}')
ax.legend(labels=['直方图', f'中位数: {RPT_1961.median():.1f}', f'均值: {RPT_1961.mean():.1f}'])
plt.xlabel('风速 (节)', fontsize=12)
plt.ylabel('频数', fontsize=12)
plt.title('1961年城市RPT风速分布直方图', fontsize=15)
plt.grid(axis='y', linestyle='--', alpha=0.5)
plt.show()

# 1961年城市MAL风速分布直方图
MAL_1961 = df.loc['1961-01-01':'1961-12-31','MAL']
MAL_1961.index = range(1, len(MAL_1961)+1)
print(MAL_1961.head(3))
ax = MAL_1961.plot.hist(bins=30, figsize=(14, 6), edgecolor='black', linewidth=0.5, alpha=0.7)
ax.axvline(MAL_1961.median(), color='red', linestyle='--', linewidth=1.5, label=f'中位数: {MAL_1961.median():.1f}')
ax.axvline(MAL_1961.mean(), color='purple', linestyle='--', linewidth=1.5, label=f'均值: {MAL_1961.mean():.1f}')
ax.legend(labels=['直方图', f'中位数: {MAL_1961.median():.1f}', f'均值: {MAL_1961.mean():.1f}'])
plt.xlabel('风速 (节)', fontsize=12)
plt.ylabel('频数', fontsize=12)
plt.title('1961年城市MAL风速分布直方图', fontsize=15)
plt.grid(axis='y', linestyle='--', alpha=0.5)
plt.show()

