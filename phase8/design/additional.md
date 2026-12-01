# Descriptive domain shift

[F] After both formal panels are complete, also score 12 fixed 128-token excerpts of Python source from the locally installed CPython 3.12.14 standard library, one file per excerpt. Use the same frozen methods as on the long WikiText panels. Selection is lexical and independent of model outputs. Each model retokenizes the same UTF-8 text. Report teacher-forced language modeling loss and accuracy, with paired article/file summaries. This measures likelihood on source code, without execution or a functional-correctness claim.
