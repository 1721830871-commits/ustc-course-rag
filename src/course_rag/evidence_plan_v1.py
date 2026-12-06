"""Resolve the course, lecturer and academic term in a query."""
from collections.abc import Mapping
import re
import unicodedata

_TERM = re.compile(r'20[0-9]{2}[春夏秋冬]')


_TERM_TEXT = re.compile(r'(?<![0-9])(20[0-9]{2})年?([春夏秋冬])(?:季)?(?:学期)?')


_YEAR = re.compile(r'(?<![0-9])(20[0-9]{2})(?:年度?|(?=的?(?:评论|点评|学期|考试|作业|给分)))')


_RELATIVE_TERM = re.compile(r'上(?:一)?学期|前一学期|去年|前年|上一年|上(?:一)?届')


_LITERAL_PREFIX = re.compile(r"(?:提到|提及|提过|写到|说到|包含|搜索)(?:过|了)?[“‘\"'「『]?$")


def _compact(text):
    return re.sub(r'\s+', '', unicodedata.normalize('NFKC', text)).casefold()


def _catalog_names(course_names):
    if course_names is None:
        return {}, {}
    if not isinstance(course_names, Mapping):
        raise ValueError('课程名称元数据格式无效')
    by_name = {}
    teachers = {}
    for course_id, entry in course_names.items():
        if type(course_id) is not int or course_id <= 0:
            raise ValueError('课程名称元数据包含无效ID')
        name = entry.get('name') if isinstance(entry, Mapping) else entry
        if isinstance(name, str) and len(key := _compact(name)) >= 2:
            by_name.setdefault(key, []).append(course_id)
        group = entry.get('teacher_group') if isinstance(entry, Mapping) else None
        if isinstance(group, str):
            teachers[course_id] = tuple(
                _compact(item) for item in re.split(r'[,，、;/；]+', group)
                if len(_compact(item)) >= 2 and _compact(item) != '未知'
            )
    return by_name, teachers


def _course_references(text, by_name):
    matches = []
    for name, ids in by_name.items():
        if name not in text:
            continue
        for match in re.finditer(re.escape(name), text):
            start, end = match.span()
            before, after = text[:start], text[end:]
            quoted = before.endswith('《') and after.startswith('》')
            leading = not before or re.search(r'(?:[春夏秋冬](?:季)?(?:学期)?|的|问|关于|说说|评价|比较|对比|和|与|、|[，,])$', before)
            trailing = not after or re.match(r'(?:课|怎么|咋样|如何|值得|的|相比|和|与|、|[？?。!,，(]|[0-9]{4}|考试|作业|给分|口碑)', after)
            if quoted or leading and trailing:
                matches.append((start, end, name, ids))
    # 长课名优先，防止“算法”从“实用算法设计”中再次匹配。
    used = set()
    kept = []
    for item in sorted(matches, key=lambda item: (-(item[1]-item[0]), item[0])):
        span = set(range(item[0], item[1]))
        if not span & used:
            kept.append(item)
            used.update(span)
    return sorted(kept)


def _term_references(text, term, known):
    refs = [(match.start(), match.end(), match[1]+match[2]) for match in _TERM_TEXT.finditer(text)
            if not _LITERAL_PREFIX.search(text[:match.start()])]
    for match in _YEAR.finditer(text):
        if _LITERAL_PREFIX.search(text[:match.start()]) or any(start <= match.start() < end for start, end, _ in refs):
            continue
        options = sorted({value for terms in known.values() for value in terms if value.startswith(match[1])})
        if term is not None and term.startswith(match[1]):
            options = [term]
        if len(options) != 1:
            return None, options
        refs.append((match.start(), match.end(), options[0]))
    return sorted(refs), []

