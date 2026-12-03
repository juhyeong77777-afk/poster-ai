"""Bounded arithmetic only. No eval, imports, attribute access or code execution."""
import ast
import operator
from fractions import Fraction
import re

OPS = {ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul,ast.Div:operator.truediv,ast.FloorDiv:operator.floordiv,ast.Mod:operator.mod,ast.Pow:operator.pow}

def calculate(question):
    expr = re.sub(r'^(계산\s*[:：]?\s*|/계산\s+)', '', question.strip()).rstrip('=? ').replace('×','*').replace('÷','/').replace('^','**')
    if not expr or len(expr)>160 or not re.fullmatch(r'[0-9. +*/%()\-]+',expr):
        return None
    try:
        tree = ast.parse(expr,mode='eval')
        if len(list(ast.walk(tree)))>64:
            return None
        def visit(node):
            if isinstance(node,ast.Constant) and type(node.value) in (int,float):
                result = Fraction(str(node.value))
            elif isinstance(node,ast.UnaryOp) and type(node.op) in (ast.UAdd,ast.USub):
                result = visit(node.operand) * (-1 if isinstance(node.op,ast.USub) else 1)
            elif isinstance(node,ast.BinOp) and type(node.op) in OPS:
                a,b = visit(node.left),visit(node.right)
                if isinstance(node.op,ast.Pow) and (b.denominator!=1 or abs(b)>30 or a.numerator.bit_length()*abs(b)>4096 or a.denominator.bit_length()*abs(b)>4096):
                    raise ValueError('exponent limit')
                result = Fraction(OPS[type(node.op)](a,b))
            else:
                raise ValueError('unsupported')
            if max(result.numerator.bit_length(),result.denominator.bit_length())>4096:
                raise ValueError('size limit')
            return result
        value=visit(tree.body)
        return str(value) if value.denominator==1 else f'{value} (약 {float(value):.12g})'
    except (ValueError,SyntaxError,ZeroDivisionError,OverflowError,RecursionError):
        return None
