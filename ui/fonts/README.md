# 面板字体

`ui/panel.py` 只从这个目录加载字体，不依赖板子上装了什么。两种字体都来自 Google，均为 SIL Open Font License 1.1。

| 文件 | 用途 | 来源 |
|---|---|---|
| `GoogleSansFlex-Regular.ttf`、`GoogleSansFlex-Bold.ttf` | 英文、数字 | [Google Sans Flex](https://fonts.google.com/specimen/Google+Sans+Flex)（[google/fonts](https://github.com/google/fonts/tree/main/ofl/googlesansflex) 里的可变字体，版本 5.000），用 fontTools 的 `instancer` 固定成静态字重 400 / 700，其余轴取默认值 |
| `NotoSansSC-Regular.otf`、`NotoSansSC-Bold.otf` | 中文 | [notofonts/noto-cjk](https://github.com/notofonts/noto-cjk) 的 `Sans/SubsetOTF/SC/`，版本 2.004 |
| `OFL-GoogleSansFlex.txt`、`OFL-NotoSansSC.txt` | 授权协议全文 | 随字体附带 |
| `TRADEMARKS-GoogleSansFlex.md` | 商标说明 | 随字体附带 |

说明：

- Google Sans Flex 没有中文字形，所以中文用同属 Google 的 Noto Sans SC。两者按字符自动切换、按基线对齐。
- 英文字体只有西文、常用标点和上下标。它没有的字符（`→`、`①`、`℃`、`ǒ` 这类拼音字母）也交给中文字体，
  规则写在 `ui/panel.py` 的 `LATIN_COVER` / `LATIN_LACKS`。更换英文字体文件时这两张表要一起改。
- “Google”“Google Sans”“Google Sans Flex”是 Google LLC 的商标，只能用来指字体本身，不要写进产品名或项目名。
