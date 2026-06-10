/* ================================================================
 * parser.y — Yacc/Bison Grammar for Triton GPU Kernel Language
 *
 * TC3002B  Computer Science Advanced Applications Development
 * Module 3: Compilers — Syntax Analysis Phase
 *
 * This grammar defines the context-free syntax of the Triton GPU
 * kernel language subset.  It is designed to work with the adapted
 * flex scanner (scanner.l) that returns token IDs defined in y.tab.h.
 *
 * The grammar covers:
 *   - Import statements (import, from...import, aliased imports)
 *   - JIT-decorated function definitions with typed parameters
 *   - Statement blocks with indentation-based structure
 *   - For-range loops with INDENT2-based bodies
 *   - Expressions with full operator precedence
 *   - Function calls, indexing/slicing, member access
 *   - Ternary expressions and comparison chains
 *   - Error recovery at statement boundaries
 *
 * Build:  bison -y -d parser.y   (produces y.tab.c and y.tab.h)
 * ================================================================ */


/* ================================================================
 * 1. DECLARATIONS SECTION
 *
 * Contains %union for semantic value types, %token declarations
 * for all terminal symbols, and %type declarations for non-
 * terminals that carry semantic values.
 * ================================================================ */
%{
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ----------------------------------------------------------------
 * External declarations — provided by the flex-generated scanner.
 *
 * line_num    : current source line (maintained by scanner)
 * yylex()     : scanner entry point, returns next token ID
 * yyerror()   : error reporting function (defined below)
 * sym_set_type(): assigns a semantic type to an identifier
 * print_symbol_tables(): prints all four symbol tables
 * ---------------------------------------------------------------- */
extern int  line_num;
extern int  yylex(void);
extern FILE *yyin;

void  yyerror(const char *msg);
void  sym_set_type(const char *lexeme, const char *type);
void  print_symbol_tables(void);

/* ----------------------------------------------------------------
 * Error tracking — counts syntax errors for the exit code.
 * ---------------------------------------------------------------- */
int error_count = 0;
%}

/* ----------------------------------------------------------------
 * Semantic value union
 *
 * The %union directive defines the C types that grammar symbols
 * can carry.  Here we use a single 256-byte string buffer, which
 * is sufficient for identifier names, numeric literals, and
 * string constants encountered in Triton source files.
 * ---------------------------------------------------------------- */
%union {
    char str[256];
}

/* ----------------------------------------------------------------
 * Token declarations
 *
 * Tokens tagged with <str> carry a semantic value (the matched
 * lexeme text).  Untagged tokens are purely syntactic markers.
 *
 * The grouping follows the scanner's token categories:
 *   - Semantic-value tokens  (literals, identifiers, soft keywords)
 *   - Keyword tokens          (reserved words)
 *   - Structural tokens       (decorator, newline, indentation)
 *   - Operator tokens         (multi-char and single-char)
 *   - Punctuation tokens      (brackets, delimiters)
 * ---------------------------------------------------------------- */
%token <str> IDENTIFIER NUMBER FLOAT_NUM STRING KW_TL KW_CONSTEXPR
%token KW_DEF KW_FOR KW_IN KW_RANGE KW_IF KW_ELIF KW_ELSE KW_IS
%token KW_NOT KW_AND KW_OR KW_RETURN KW_ASSERT
%token KW_TRUE KW_FALSE KW_NONE KW_IMPORT KW_FROM KW_AS
%token JIT_DECORATOR NEWLINE INDENT1 INDENT2
%token OP_FLOOR_DIV OP_LE OP_GE OP_EQ OP_NEQ OP_POW
%token OP_PLUS_EQ OP_MINUS_EQ OP_STAR_EQ OP_DIV_EQ
%token OP_AND_EQ OP_OR_EQ OP_XOR_EQ OP_FLOOR_DIV_EQ
%token LPAREN RPAREN LBRACKET RBRACKET COLON COMMA ASSIGN
%token OP_PLUS OP_MINUS OP_STAR OP_DIV OP_MOD OP_AND OP_XOR OP_LT OP_GT
%token DOT AT OP_PIPE OP_TILDE

/* ----------------------------------------------------------------
 * Non-terminal type declarations
 *
 * The 'name' non-terminal carries a string value because it is
 * used in semantic actions that call sym_set_type() with the
 * identifier's lexeme.
 * ---------------------------------------------------------------- */
%type <str> name

/* Enable verbose error messages — bison reports unexpected/expected tokens */
%define parse.error verbose


%%
/* ================================================================
 * 2. GRAMMAR RULES SECTION
 *
 * The grammar is organized top-down, from the start symbol
 * (program) through increasingly detailed productions.
 *
 * Each subsection is annotated with the corresponding EBNF rule
 * from the language specification (triton.ebnf).
 *
 * Error recovery:
 *   The 'error' pseudo-token is used at statement boundaries
 *   (line_content) so that a single malformed line does not
 *   abort the entire parse.
 * ================================================================ */


/* ================================================================
 * 4.1 Program Structure
 *
 * A Triton program consists of optional import statements followed
 * by a @triton.jit decorator and a function definition.
 *
 * EBNF:
 *   program     = imports "@triton.jit" [comment] NEWLINE func_def
 *   imports     = { NEWLINE | import_line NEWLINE }
 *   import_line = "import" dotted_name ["as" name]
 *               | "from" dotted_name "import" import_names
 *               | comment
 *   dotted_name = name { "." name }
 *   import_names = import_name { "," import_name }
 *   import_name  = name ["as" name]
 * ================================================================ */

program
    : imports decorators JIT_DECORATOR NEWLINE func_def
    ;

/* decorators — zero or more decorator lines before @triton.jit.
 * Handles @triton.autotune(...), @triton.heuristics(...), etc. */
decorators
    : /* empty */
    | decorators AT dotted_name NEWLINE
    | decorators AT dotted_name LPAREN call_args RPAREN NEWLINE
    ;

imports
    : /* empty */
    | imports NEWLINE
    | imports import_line NEWLINE
    ;

import_line
    : KW_IMPORT dotted_name
    | KW_IMPORT dotted_name KW_AS name
    | KW_FROM dotted_name KW_IMPORT import_names
    ;

dotted_name
    : name
    | dotted_name DOT name
    ;

import_names
    : import_name
    | import_names COMMA import_name
    ;

import_name
    : name
    | name KW_AS name
    ;


/* ================================================================
 * 4.2 Function Definition
 *
 * A function definition starts with 'def', followed by the
 * function name, a parenthesized parameter list, a colon, and
 * an indented body.
 *
 * Parameters can be plain names or typed with tl.constexpr.
 * The semantic action calls sym_set_type() to record each
 * identifier's role in the symbol table.
 *
 * The scanner suppresses NEWLINE and INDENT inside parentheses,
 * so the parameter list grammar does not need continuation-line
 * handling — multi-line parameter lists just work.
 *
 * EBNF:
 *   func_def   = "def" name "(" param_list ")" ":" [comment] NEWLINE body
 *   param_list = param { "," param }
 *   param      = name | name ":" "tl" "." "constexpr"
 * ================================================================ */

func_def
    : KW_DEF name LPAREN param_list RPAREN COLON NEWLINE body
        { sym_set_type($2, "function"); }
    ;

param_list
    : param
    | param_list COMMA param
    | param_list COMMA
    ;

param
    : name
        { sym_set_type($1, "parameter"); }
    | name COLON expr
        { sym_set_type($1, "parameter"); }
    | name COLON expr ASSIGN expr
        { sym_set_type($1, "parameter"); }
    | OP_STAR name
        { sym_set_type($2, "parameter"); }
    ;


/* ================================================================
 * 4.3 Body and Statements
 *
 * The function body consists of INDENT1-prefixed lines.  Each
 * line may be a for-statement, a general statement, or a comment.
 *
 * For-loops contain INDENT2-prefixed lines in their body.
 *
 * DESIGN NOTE: Each body_elem and for_elem includes its trailing
 * NEWLINE.  This lets the parser decide what comes next based on
 * the token after NEWLINE (INDENT2 = for-loop continues, INDENT1 =
 * back to body, EOF = done), avoiding a reduce/reduce conflict.
 *
 * EBNF:
 *   body         = body_line { [comment] NEWLINE body_line }
 *   body_line    = INDENT1 for_stmt | INDENT1 stmt_content | INDENT1 comment
 *   for_stmt     = "for" name "in" "range(" expr "," expr "," expr "):"
 *                  [comment] NEWLINE for_body
 *   for_body     = for_line { [comment] NEWLINE for_line }
 *   for_line     = INDENT2 stmt_content | INDENT2 comment
 *   stmt_content = name ":" "tl.constexpr" "=" expr
 *                | name "=" expr
 *                | expr
 * ================================================================ */

/* line_content — shared between body and for-loop lines.
 * Factored out to avoid rule duplication. */
line_content
    : stmt_content
    | error                          { yyerrok; }
    ;

body
    : body_elem
    | body body_elem
    ;

/* body_elem — one element of the function body.
 * Each element includes its trailing NEWLINE.  Blank lines
 * (bare NEWLINE without INDENT) are consumed here too.
 * Compound statements (for, if) consume their own sub-bodies. */
body_elem
    : INDENT1 for_stmt
    | INDENT1 if_stmt
    | INDENT1 line_content NEWLINE
    | INDENT1 line_content
    | INDENT1 NEWLINE
    | NEWLINE
    ;

/* for_stmt — for-range loop header.
 * Supports 2-arg range(start, stop) and 3-arg range(start, stop, step). */
for_stmt
    : KW_FOR name KW_IN KW_RANGE LPAREN expr COMMA expr COMMA expr RPAREN COLON NEWLINE for_body
        { sym_set_type($2, "loop_var"); }
    | KW_FOR name KW_IN KW_RANGE LPAREN expr COMMA expr RPAREN COLON NEWLINE for_body
        { sym_set_type($2, "loop_var"); }
    | KW_FOR name KW_IN KW_RANGE LPAREN expr RPAREN COLON NEWLINE for_body
        { sym_set_type($2, "loop_var"); }
    | KW_FOR name KW_IN expr COLON NEWLINE for_body
        { sym_set_type($2, "loop_var"); }
    ;

for_body
    : for_elem
    | for_body for_elem
    ;

/* for_elem — one element of a for-loop body.
 * Requires INDENT2 (8 spaces).  Supports nested compound statements. */
for_elem
    : INDENT2 line_content NEWLINE
    | INDENT2 line_content
    | INDENT2 NEWLINE
    | INDENT2 for_stmt
    | INDENT2 if_stmt
    ;

/* if_stmt — if / elif / else chain.
 * Each branch has a colon, newline, and indented body.
 * The body reuses the same body_elem/for_elem mechanism at
 * the next indentation level.  For simplicity, if-bodies use
 * INDENT2 when the if is at INDENT1 level. */
if_stmt
    : KW_IF expr COLON NEWLINE if_body elif_chain
    ;

elif_chain
    : /* empty */
    | elif_chain INDENT1 KW_ELIF expr COLON NEWLINE if_body
    | elif_chain INDENT1 KW_ELSE COLON NEWLINE if_body
    ;

if_body
    : if_body_elem
    | if_body if_body_elem
    ;

if_body_elem
    : INDENT2 line_content NEWLINE
    | INDENT2 line_content
    | INDENT2 NEWLINE
    | INDENT2 for_stmt
    | INDENT2 if_stmt
    | NEWLINE
    ;

/* stmt_content — the core of a statement line (without indent).
 *
 * Supports:
 *   - Typed assignment:    name : tl.constexpr = expr
 *   - Plain assignment:    name = expr
 *   - Tuple unpack:        name, name, ... = expr
 *   - Augmented assign:    name += expr  (and -=, *=, etc.)
 *   - Return:              return expr
 *   - Assert:              assert expr
 *   - Bare expression:     expr  (e.g., function calls)
 *
 * Ambiguity note: shift-over-reduce on ASSIGN/COLON after name
 * is resolved correctly by yacc's default. */
stmt_content
    : name COLON expr ASSIGN expr
        { sym_set_type($1, "variable"); }
    | name ASSIGN expr
        { sym_set_type($1, "variable"); }
    | name augmented_op expr
        { sym_set_type($1, "variable"); }
    | name_list ASSIGN expr
    | name_list ASSIGN expr COMMA expr_list
    | expr ASSIGN expr
    | expr augmented_op expr
    | KW_RETURN expr
    | KW_RETURN
    | KW_ASSERT expr
    | expr
    ;

/* name_list — comma-separated names for tuple unpacking (a, b = ...) */
name_list
    : name COMMA name
    | name_list COMMA name
    ;

/* augmented_op — compound assignment operators */
augmented_op
    : OP_PLUS_EQ
    | OP_MINUS_EQ
    | OP_STAR_EQ
    | OP_DIV_EQ
    | OP_AND_EQ
    | OP_OR_EQ
    | OP_XOR_EQ
    | OP_FLOOR_DIV_EQ
    ;


/* ================================================================
 * 4.4 Expressions — Operator Precedence (low to high)
 *
 * The expression grammar encodes operator precedence through
 * a chain of non-terminal levels:
 *
 *   1. ternary      (lowest)   —  a if b else c
 *   2. or_expr                  —  or  (logical)
 *   3. and_expr                 —  and (logical)
 *   4. not_expr                 —  not (logical prefix)
 *   5. comparison               —  <, >, <=, >=, ==, !=, is, not in, in
 *   6. bitor                    —  |
 *   7. bitxor                   —  ^
 *   8. bitand                   —  &
 *   9. add_expr                 —  +, -
 *  10. mul_expr                 —  *, /, //, %
 *  11. power                    —  **  (right-associative)
 *  12. unary                    —  -, ~ (prefix)
 *  13. primary      (highest)  —  atoms, calls, indexing
 * ================================================================ */

expr
    : ternary
    ;

ternary
    : or_expr
    | or_expr KW_IF or_expr KW_ELSE ternary
    ;

or_expr
    : and_expr
    | or_expr KW_OR and_expr
    ;

and_expr
    : not_expr
    | and_expr KW_AND not_expr
    ;

not_expr
    : comparison
    | KW_NOT not_expr
    ;

comparison
    : bitor
    | bitor comp_op bitor
    | bitor KW_IS bitor
    | bitor KW_IS KW_NOT bitor
    | bitor KW_NOT KW_IN bitor
    | bitor KW_IN bitor
    ;

comp_op
    : OP_LE
    | OP_GE
    | OP_EQ
    | OP_NEQ
    | OP_LT
    | OP_GT
    ;

bitor
    : bitxor
    | bitor OP_PIPE bitxor
    ;

bitxor
    : bitand
    | bitxor OP_XOR bitand
    ;

bitand
    : add_expr
    | bitand OP_AND add_expr
    ;

add_expr
    : mul_expr
    | add_expr OP_PLUS mul_expr
    | add_expr OP_MINUS mul_expr
    ;

mul_expr
    : power
    | mul_expr OP_STAR power
    | mul_expr OP_DIV power
    | mul_expr OP_FLOOR_DIV power
    | mul_expr OP_MOD power
    ;

power
    : unary
    | unary OP_POW power
    ;

unary
    : primary
    | OP_MINUS primary
    | OP_TILDE primary
    ;


/* ================================================================
 * 4.5 Primary, Callable, Suffixes, Literals
 *
 * Primary expressions are the highest-precedence atoms.  A primary
 * is either a callable (name or parenthesized expression) followed
 * by zero or more suffixes (call, index, member access), or a
 * literal value.
 *
 * This structure allows chained access like:
 *   tl.load(ptr + offsets, mask=mask)
 *   x[0:n, :]
 *
 * EBNF:
 *   primary   = callable { suffix } | literal
 *   callable  = name | "(" expr ")"
 *   suffix    = "(" call_args ")" | "[" index "]" | "." name
 *   literal   = FLOAT_NUM | NUMBER | STRING | True | False | None | list_lit
 *   list_lit  = "[" expr_list "]"
 * ================================================================ */

primary
    : callable suffix_list
    | literal
    ;

callable
    : name
    | LPAREN expr RPAREN
    ;

suffix_list
    : /* empty */
    | suffix_list suffix
    ;

suffix
    : LPAREN call_args RPAREN
    | LBRACKET index RBRACKET
    | DOT name
    ;

literal
    : FLOAT_NUM
    | NUMBER
    | STRING
    | KW_TRUE
    | KW_FALSE
    | KW_NONE
    | list_lit
    | tuple_lit
    ;

/* tuple_lit — parenthesized tuple: (expr, expr, ...) */
tuple_lit
    : LPAREN expr COMMA RPAREN
    | LPAREN expr COMMA expr_list RPAREN
    ;

list_lit
    : LBRACKET expr_list RBRACKET
    ;

expr_list
    : expr
    | expr_list COMMA expr
    ;


/* ================================================================
 * 4.6 Call Arguments
 *
 * Function call arguments support both positional and keyword
 * arguments.  Keyword arguments have the form name=expr.
 *
 * EBNF:
 *   call_args = [ arg_list ]
 *   arg_list  = arg { "," arg }
 *   arg       = name "=" expr | expr
 * ================================================================ */

call_args
    : /* empty */
    | arg_list
    ;

arg_list
    : arg
    | arg_list COMMA arg
    | arg_list COMMA
    ;

arg
    : name ASSIGN expr
    | expr
    ;


/* ================================================================
 * 4.7 Index/Slice
 *
 * Array indexing supports multi-dimensional access with comma-
 * separated index elements.  Each element is either a colon
 * (full slice) or an expression.
 *
 * EBNF:
 *   index      = index_elem { "," index_elem }
 *   index_elem = ":" | expr
 * ================================================================ */

index
    : index_elem
    | index COMMA index_elem
    ;

index_elem
    : COLON
    | expr
    ;


/* ================================================================
 * 4.8 Utility Rules
 *
 * name — an identifier or a soft keyword (tl, constexpr) that
 *         can also serve as a name in expressions.
 *
 * NOTE: The scanner discards comments and suppresses NEWLINE/INDENT
 * inside parentheses/brackets (paren_depth > 0), so the grammar
 * needs no comment or continuation-line rules.
 * ================================================================ */

name
    : IDENTIFIER                     { strcpy($$, $1); }
    | KW_TL                          { strcpy($$, $1); }
    | KW_CONSTEXPR                   { strcpy($$, $1); }
    ;


%%
/* ================================================================
 * 3. USER CODE SECTION
 *
 * Contains the error reporting function and the program entry
 * point.  The parser calls yyerror() when it encounters a syntax
 * error; main() orchestrates the overall analysis pipeline.
 * ================================================================ */

/* ----------------------------------------------------------------
 * yyerror — Syntax error reporting.
 *
 * Prints the error message to stderr with the current line number
 * from the scanner.  Increments the global error counter so main()
 * can determine the exit code.
 * ---------------------------------------------------------------- */
void yyerror(const char *msg)
{
    fprintf(stderr, ">>> Error sintactico en linea %d: %s\n",
            line_num, msg);
    error_count++;
}

/* ----------------------------------------------------------------
 * main — Entry point for the Triton syntax analyzer.
 *
 * Opens the source file specified as a command-line argument,
 * runs the parser (which drives the scanner), prints the symbol
 * tables, and reports success or failure.
 * ---------------------------------------------------------------- */
int main(int argc, char *argv[])
{
    if (argc < 2) {
        fprintf(stderr, "Uso: %s <archivo_fuente>\n", argv[0]);
        return 1;
    }

    yyin = fopen(argv[1], "r");
    if (!yyin) {
        fprintf(stderr, "Error: no se puede abrir '%s'\n", argv[1]);
        return 1;
    }

    printf("========================================\n");
    printf("    TRITON SYNTAX ANALYZER OUTPUT\n");
    printf("========================================\n");
    printf("Archivo: %s\n", argv[1]);
    printf("========================================\n\n");

    yyparse();

    print_symbol_tables();

    fclose(yyin);

    printf("\n========================================\n");
    if (error_count == 0) {
        printf("El programa es sintacticamente correcto.\n");
    } else {
        printf("Se encontraron %d error(es) sintactico(s).\n", error_count);
    }
    printf("========================================\n");

    return (error_count == 0) ? 0 : 1;
}
