CC      = gcc
YACC    = bison
FLEX    = flex
TARGET  = triton_parser

all: $(TARGET)

y.tab.c y.tab.h: parser.y
	$(YACC) -y -d parser.y

lex.yy.c: scanner.l y.tab.h
	$(FLEX) scanner.l

$(TARGET): y.tab.c lex.yy.c
	$(CC) -o $(TARGET) y.tab.c lex.yy.c

clean:
	rm -f y.tab.c y.tab.h lex.yy.c $(TARGET)

test: $(TARGET)
	python3 -m pytest tests/test_parser.py -v

.PHONY: all clean test
