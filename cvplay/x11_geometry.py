"""Read-only logical X11 display evidence, not physical monitor or DPI proof."""
MAX_REGIONS=32


def valid_rect(rect):
    return (type(rect) in (tuple,list) and len(rect)==4 and
            all(type(n) is int and 0<=n<=65535 for n in rect) and
            rect[0]<rect[2] and rect[1]<rect[3])


def contains(outer,inner):
    return (valid_rect(outer) and valid_rect(inner) and
            outer[0]<=inner[0]<inner[2]<=outer[2] and
            outer[1]<=inner[1]<inner[3]<=outer[3])


def logical_regions(connection,root):
    """Report server-reported Xinerama regions, never invent a monitor."""
    try:
        if not connection.has_extension("XINERAMA") or not connection.xinerama_is_active():
            return None
        response=connection.xinerama_query_screens()
        if not 1<=response.number<=MAX_REGIONS or len(response.screens)!=response.number:
            return None
        rows=[]
        for region in response.screens:
            rect=(region.x,region.y,region.x+region.width,region.y+region.height)
            if not contains(root,rect):
                return None
            rows.append(rect)
        return sorted(set(rows))
    except Exception:
        return None


def evidence(root,client,regions):
    if not valid_rect(root) or tuple(root[:2])!=(0,0) or not contains(root,client):
        raise ValueError("Invalid X11 root or client geometry")
    if regions is not None:
        if (type(regions) not in (tuple,list) or not 1<=len(regions)<=MAX_REGIONS or
                not all(contains(root,r) for r in regions)):
            raise ValueError("Invalid X11 logical regions")
        regions=sorted(set(tuple(r) for r in regions))
    matching=[r for r in regions or () if contains(r,client)]
    return dict(root=list(root),client=list(client),
                logical_regions=[list(r) for r in regions] if regions is not None else None,
                containing_regions=[list(r) for r in matching],
                physical_monitors_verified=False,dpi_verified=False)


def valid_evidence(row,root,client):
    if (type(row) is not dict or row.get("physical_monitors_verified") is not False or
            row.get("dpi_verified") is not False):
        return False
    try:
        return row==evidence(root,client,row["logical_regions"])
    except (ValueError,KeyError,TypeError):
        return False
