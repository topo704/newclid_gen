#include "predicate/tangent.hpp"
#include "type/slope.hpp"
#include <vector>

using namespace std;

Tangent::Tangent(const Point &o, const Point &t, const Point &p)
    : _o(o), _t(t), _p(p) {}

Tangent::Tangent(const vector<statement_arg> &args)
    : _o(args[0].point), _t(args[1].point), _p(args[2].point) {}

string Tangent::name() const
{
    return "tangent";
}

vector<Point> Tangent::points() const
{
    return {_o, _t, _p};
}

vector<statement_arg> Tangent::args() const
{
    return {_o, _t, _p};
}

unique_ptr<Statement> Tangent::replace(Point p, Point q) const
{
    Point new_o = (_o == p) ? q : _o;
    Point new_t = (_t == p) ? q : _t;
    Point new_p = (_p == p) ? q : _p;

    return make_unique<Tangent>(new_o, new_t, new_p);
}

unique_ptr<Statement> Tangent::clone() const
{
    return make_unique<Tangent>(*this);
}

unique_ptr<Statement> Tangent::normalize() const
{
    return make_unique<Tangent>(_o, _t, _p);
}

bool Tangent::check_nondegen() const
{
    return !(_o.is_close(_t)) && !(_t.is_close(_p)) && !(_o.is_close(_p));
}

bool Tangent::check_equations() const
{
    return perp_otp().check_equations();
}

ostream &Tangent::print(ostream &os) const
{
    return os << "tangent(" << _o << ", " << _t << ", " << _p << ")";
}

Perp Tangent::perp_otp() const
{
    return Perp(Slope(_o, _t), Slope(_t, _p));
}

vector<unique_ptr<Equation>> Tangent::as_equation_dist(bool exp) const
{
    vector<unique_ptr<Equation>> result;
    if (!exp)
    {
        return result;
    }
    return result;
}
